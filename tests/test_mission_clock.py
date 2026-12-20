"""Relative deadlines must survive host corrections, process loss and sleep."""
import json

import pytest

from qfe_infra import mission_clock as clock
from qfe_infra import mission_store, qah, wake
from qfe_infra.paper import operations as op
from qfe_infra.paper.feed import synthetic_stream
from qfe_infra.portfolio_mission import Constant, resume_portfolio, start_portfolio


@pytest.fixture
def ticks(monkeypatch):
    instant = ["boot-a", 100_000_000_000]
    monkeypatch.setattr(clock, "_boot_clock", lambda: tuple(instant))
    return instant


def state():
    return dict(summary=dict(expires_at=None, budget=dict(seconds=30)),
                start=1000., timer=clock.start_timer())


def test_relative_duration_includes_sleep_and_does_not_refund_forward_jump(ticks):
    task = state()
    ticks[1] += 5_000_000_000
    assert wake.budget_status(task, False, 990.) == (None, 5.)
    assert wake.budget_status(task, False, 1020.) == (None, 20.)
    restored = json.loads(json.dumps(task))
    ticks[1] += 10_000_000_000
    assert wake.budget_status(restored, False, 1002.) == ("budget_exhausted", 30.)
    assert wake.stop_reason(restored, True, 1003.) == "cancelled"


def test_absolute_grant_and_wall_clock_do_not_gain_time(ticks):
    task = state()
    task["summary"]["expires_at"] = 1005.
    assert wake.stop_reason(task, False, 999.) == "budget_exhausted"
    ticks[1] += 5_000_000_000
    assert wake.stop_reason(task, False, 1001.) == "expired"
    task["summary"].update(grant=dict(clock="wall"), expires_at=None)
    assert clock.elapsed(task, 999.) < 0


def test_restart_and_unavailable_clock_never_reset_a_charge(ticks, monkeypatch):
    task = state()
    assert clock.elapsed(task, 1005.) == 5.
    ticks[1] -= 1
    assert clock.elapsed(task, 1006.) < 0
    ticks[:] = ["boot-b", 500]
    assert clock.elapsed(task, 1004.) < 0
    assert clock.elapsed(task, 1012.) == 12.
    with monkeypatch.context() as patch:
        patch.setattr(clock, "_boot_clock", lambda: None)
        assert clock.elapsed(task, 1011.) < 0
        assert clock.elapsed(task, 1016.) < 0
    ticks[1] += 60_000_000_000
    assert clock.elapsed(task, 1017.) == 72.
    assert wake.stop_reason(task, False, 1016.) == "budget_exhausted"
    assert clock.elapsed(dict(start=1000.), 999.) < 0


def test_research_recovery_records_monotone_elapsed_after_wall_correction(tmp_path, ticks, monkeypatch):
    model = qah.Scripted()
    mid = qah.create_mission(tmp_path, model, budget=qah.Budget(seconds=30.))
    store = mission_store.MissionStore(tmp_path, mid)
    start = store.load()["start"]
    for mod in (qah, mission_store):
        monkeypatch.setattr(mod, "time", lambda: start-10.)
    ticks[1] += 2_000_000_000
    assert qah.resume_mission(tmp_path, mid, model, max_steps=1)["phase"] == "ready"
    saved = store.load()
    assert 2 <= saved["timer"]["spent"] < 3
    ticks[1] += 31_000_000_000
    result = qah.resume_mission(tmp_path, mid, model)
    assert result["status"] == "budget_exhausted" and result["calls"] == 1
    trace = [json.loads(line)["elapsed"] for line in (store.path/"trace.jsonl").read_text().splitlines()]
    assert trace == sorted(trace) and trace[-1] >= 33.


def test_replay_uses_host_elapsed_and_keeps_market_clock_independent(tmp_path, ticks, monkeypatch):
    grant = op.Grant(account="paper", clock="replay", lifetime_seconds=30)
    mid = op.start(tmp_path, grant=grant)
    start = mission_store.MissionStore(tmp_path, mid).load()["start"]
    monkeypatch.setattr(op, "time", lambda: start-5.)
    ticks[1] += 1_000_000_000
    first = op.run(tmp_path, mid, synthetic_stream(periods=11), paper_account=grant.account)
    assert first["frame_count"] == 22 and first["working"]
    ticks[1] += 30_000_000_000
    end = op.run(tmp_path, mid, synthetic_stream(periods=12), paper_account=grant.account)
    assert end["halt_reason"] == "expired" and not end["working"] and not end["fills"]


def test_simulation_exhaustion_before_resume_even_if_wall_clock_lags(tmp_path, ticks):
    model = Constant("fixed")
    mid = start_portfolio(tmp_path, model, simulation=True)
    ticks[1] += 90_000_000_000
    result = resume_portfolio(tmp_path, mid, model, simulation=True)
    assert result["status"] == "budget_exhausted" and result["steps"] == 0


def test_expired_notification_cannot_revive_on_later_wall_correction(tmp_path, ticks, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from qfe_infra.research_memory import CUTOFF

    now = datetime.now(timezone.utc)
    rule = wake.Subscription(source="s", topic="test", steps_per_wake=1, max_wakes=2, max_age_seconds=60)
    model = qah.Scripted()
    mid = qah.create_mission(tmp_path, model, subscription=rule, expires_at=now+timedelta(seconds=20))
    event = wake.Release(source="s", topic="test", observed_at=CUTOFF, published_at=CUTOFF,
                         available_at=CUTOFF, received_at=CUTOFF, revision=1, content_sha256="1"*64)
    monkeypatch.setattr(wake, "time", lambda: now.timestamp()+25)
    assert wake.notify(tmp_path, mid, event, as_of=CUTOFF) == "expired"
    ticks[1] += 2_000_000_000
    monkeypatch.setattr(wake, "time", lambda: now.timestamp()+3)
    assert wake.notify(tmp_path, mid, event, as_of=CUTOFF) == "expired"
    report = qah.resume_mission(tmp_path, mid, model)
    assert report["status"] == "expired" and not report["calls"] and not report["wakes"]


def test_old_quote_stays_stale_on_wall_correction_and_no_early_receipts(tmp_path, ticks, monkeypatch):
    from datetime import timedelta

    first, _ = synthetic_stream(periods=1)
    wall = first.received_at
    monkeypatch.setattr(op, "utc_now", lambda: wall)
    grant = op.Grant(account="age", clock="wall", max_age_seconds=60)
    mid = op.start(tmp_path, grant=grant)
    old = op.start(tmp_path, grant=grant)
    r = op.run(tmp_path, mid, [first], paper_account=grant.account)
    assert r["frame_count"] == 1 and not r["stale"]
    ticks[1] += 120_000_000_000
    wall += timedelta(seconds=2)
    r = op.status(tmp_path, mid)
    assert r["age_seconds"] >= 120 and r["stale"]
    r = op.run(tmp_path, old, [first], paper_account=grant.account)
    assert r["last_event"] == "stale" and not r["frame_count"]
    future = first.model_copy(update={"received_at": wall+timedelta(seconds=10)})
    assert op.run(tmp_path, old, [future], paper_account=grant.account)["last_event"] == "future"
