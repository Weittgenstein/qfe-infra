from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys

import pytest

from qfe_infra import qah
from qfe_infra.experiments.archive import digest
from qfe_infra.mission_store import MissionStore
from qfe_infra.paper import operations as op
from qfe_infra.paper.broker import PaperBroker
from qfe_infra.paper.contract import Disconnected
from qfe_infra.paper.feed import synthetic_stream
from qfe_infra.paper_mission import resume_paper, start_paper
from qfe_infra.portfolio_mission import (DEFAULT, Constant, Intent, resume_portfolio, start_portfolio)


GRANT = op.Grant(account="dedicated", clock="replay")
FEED = tuple(synthetic_stream())


class Probe:
    configuration_sha256 = digest("paper_probe")

    def __init__(self, transform=lambda v: v):
        self.views = []
        self.transform = transform

    def propose(self, view):
        self.views.append(view)
        raw = dict(request=view.request, as_of=view.as_of, rule="fixed", tokens=7)
        return self.transform(raw)


def start(root, model, **opts):
    return start_paper(root, model, grant=GRANT, paper_orders=True, **opts)


def run(root, mid, model, events=FEED, *, process=False, **options):
    return resume_paper(root, mid, model, events, paper_account=GRANT.account,
                        paper_orders=True, process=process, **options)


def test_research_and_portfolio_authorization_are_separate(tmp_path):
    model = Constant("fixed")
    with pytest.raises(PermissionError):
        start_paper(tmp_path, model, grant=GRANT, paper_orders=1)
    with pytest.raises(ValueError):
        start(tmp_path, model, budget=DEFAULT.model_copy(update={"attempts": 1}))
    sim = start_portfolio(tmp_path, model, simulation=True)
    with pytest.raises(PermissionError):
        run(tmp_path, sim, model)
    mid = start(tmp_path, model)
    with pytest.raises(ValueError):
        resume_portfolio(tmp_path, mid, model, simulation=True)
    with pytest.raises(PermissionError):
        resume_paper(tmp_path, mid, model, FEED, paper_account=GRANT.account)
    with pytest.raises(PermissionError):
        resume_paper(tmp_path, mid, model, FEED, paper_account="other", paper_orders=True)
    with pytest.raises(PermissionError):
        op.run(tmp_path, mid, FEED, paper_account=GRANT.account)
    with pytest.raises(PermissionError):
        run(tmp_path, mid, Constant("minimum"))
    with pytest.raises(PermissionError):
        qah.mission_status(tmp_path, mid)
    with pytest.raises(PermissionError):
        qah.cancel_mission(tmp_path, mid)
    with pytest.raises(PermissionError):
        qah.resume_mission(tmp_path, mid, qah.Scripted(), read_only=True)
    assert not op.status(tmp_path, mid)["stop_requested"]
    assert op.status(tmp_path, mid)["frame_count"] == 0


def test_unknown_order_and_replayed_notifications_do_not_reinvoke_model(tmp_path):
    model = Probe()
    mid = start(tmp_path, model)
    a = run(tmp_path, mid, model, process=True, lose_reply=True)
    assert a["unknown"] == "submit" and a["tokens"] == 7 and len(model.views) == 1
    assert not model.views[0].permissions
    assert not {"order", "positions", "account", "paper_orders"} & model.views[0].model_dump().keys()
    fresh = Probe()
    b = run(tmp_path, mid, fresh)
    assert b["steps"] == 3 and len(fresh.views) == 2
    assert b["tokens"] == 21 and fresh.views[0].tokens_left == DEFAULT.tokens-7
    assert b["duplicates"] == 22 and b["recovered"] == 1 and b["submissions"] == b["order_count"] == 6
    assert run(tmp_path, mid, fresh)["ledger_sha256"] == b["ledger_sha256"]
    assert len(fresh.views) == 2
    events = [json.loads(s) for s in (MissionStore(tmp_path, mid).path/"trace.jsonl").read_text().splitlines()]
    assert len({e["model_call_id"] for e in events if e["kind"] == "observation"}) == 3
    assert len([e for e in events if e["kind"] == "allocation"]) == 3


def test_agent_eligibility_precedes_cash_effects(tmp_path):
    model = Constant("expand")
    mid = start(tmp_path, model)
    result = run(tmp_path, mid, model)
    assert result["steps"] == 3 and result["alerts"] == {"gross_limit": 3}
    assert result["cash"] == result["nav"] == 10_000_000 and result["submissions"] == 0


def test_unfunded_book_stops_after_confirmed_fill(tmp_path):
    model = Constant("fixed")
    mid = start(tmp_path, model)
    opening = FEED[22].frame.model_copy(update={
        "prices": (("A", 100), ("B", 9_999_899), ("C", 100)),
        "capacity": (("B", 1), ("C", 0)),
    })
    events = (*FEED[:22], FEED[22].model_copy(update={"frame": opening}), FEED[23])
    report = run(tmp_path, mid, model, events)
    assert report["stopped"] and report["halt_reason"] == "portfolio_unavailable"
    assert report["cash"] == 0 and report["positions"] == {"B": 1} and report["fees"] == 101
    assert run(tmp_path, mid, model)["ledger_sha256"] == report["ledger_sha256"]


def test_malformed_delivery_does_not_advance_agent(tmp_path):
    model = Probe()
    mid = start(tmp_path, model)
    report = run(tmp_path, mid, model, (*FEED[:21], {}, FEED[21]))
    assert report["alerts"] == {"malformed_stream": 1}
    assert report["frame_count"] == 21 and not model.views
    assert run(tmp_path, mid, model, FEED[21:22])["steps"] == 1


@pytest.mark.parametrize("change,reason", [
    ({"rule": "paper_order"}, "invalid_intent"), ({"symbol": "A"}, "invalid_intent"),
    ({"rule": "open_holdout"}, "invalid_intent"), ({"permissions": ["send"]}, "invalid_intent"),
    ({"request": "a"*64}, "stale_intent"), ({"as_of": "2022-01-01"}, "stale_intent"),
    ({"tokens": 6000}, "budget_exhausted")
])
def test_model_cannot_inject_orders_or_reuse_old_intent(tmp_path, change, reason):
    model = Probe(lambda data: dict(data, **change))
    mid = start(tmp_path, model)
    report = run(tmp_path, mid, model)
    assert report["stopped"] and report["halt_reason"] == reason and report["order_count"] == 0
    assert report["tokens"] == change.get("tokens", 7) and report["tokens_complete"]


@pytest.mark.parametrize("caps", [{"steps": 1}, {"tokens": 7}, {"context_bytes": 32}])
def test_model_limits_survive_restart(tmp_path, caps):
    model = Probe()
    mid = start(tmp_path, model, budget=DEFAULT.model_copy(update=caps))
    run(tmp_path, mid, model, FEED[:22])
    report = run(tmp_path, mid, model, FEED[22:])
    assert report["stopped"]
    assert report["halt_reason"] == ("context_exhausted" if "context_bytes" in caps else "budget_exhausted")
    assert report["steps"] == len(model.views) <= 1


def test_uncertain_inference_survives_second_outage(tmp_path, monkeypatch):
    def crash(data):
        raise SystemExit(44)
    model = Probe(crash)
    mid = start(tmp_path, model)
    with pytest.raises(SystemExit):
        run(tmp_path, mid, model)
    def offline(*a, **k):
        raise Disconnected()
    with monkeypatch.context() as patch:
        patch.setattr(op, "PaperBroker", offline)
        assert run(tmp_path, mid, model)["phase"] == "disconnected"
    sealed = run(tmp_path, mid, model)
    assert sealed["stopped"] and sealed["halt_reason"] == "unknown_inference"
    assert not sealed["tokens_complete"] and not sealed["order_count"] and len(model.views) == 1


def test_stop_while_model_is_running_fences_external_account(tmp_path):
    def stop_now(data):
        requested = op.stop(tmp_path, mid, paper_account=GRANT.account)
        assert requested["stop_requested"] and not requested["stopped"]
        assert PaperBroker(MissionStore(tmp_path, mid).path/"paper.sqlite3", GRANT.account).snapshot().stopped
        return data
    model = Probe(stop_now)
    mid = start(tmp_path, model)
    result = run(tmp_path, mid, model)
    assert result["stopped"] and result["halt_reason"] == "cancelled"
    assert not result["order_count"] and result["tokens"] == 7


def test_latency_during_inference_closes_gate(tmp_path, monkeypatch):
    clock = FEED[0].received_at
    def deliveries():
        nonlocal clock
        for d in FEED:
            clock = d.received_at
            yield d
    def slow(data):
        nonlocal clock
        clock += timedelta(seconds=70)
        return Intent(**data)
    monkeypatch.setattr(op, "utc_now", lambda: clock)
    model = Probe(slow)
    mid = start_paper(tmp_path, model, grant=op.Grant(account=GRANT.account), paper_orders=True)
    result = run(tmp_path, mid, model, deliveries())
    assert result["stopped"] and result["halt_reason"] == "stale_pending"
    assert not result["submissions"] and result["tokens"] == 7


def test_manifest_cannot_be_replaced_with_different_intent(tmp_path):
    model = Probe()
    mid = start(tmp_path, model)
    run(tmp_path, mid, model, FEED[:22])
    store = MissionStore(tmp_path, mid)
    state = store.load()
    state["decisions"][0]["intent"]["request"] = "f"*64
    store.save(state, "test_edit")
    result = run(tmp_path, mid, model)
    assert result["phase"] == "blocked" and not result["fills"]
    assert PaperBroker(store.path/"paper.sqlite3", GRANT.account).snapshot().stopped


def test_cli_authorization_and_external_worker_restart(tmp_path):
    def cli(*args, rc=0):
        result = subprocess.run([sys.executable, "-m", "qfe_infra.paper", "--root", tmp_path, *args],
                                capture_output=True, text=True, timeout=30)
        assert result.returncode == rc, result.stderr
        return json.loads(result.stdout)
    grant = ("--paper-account", "example")
    auth = (*grant, "--agent-rule", "fixed", "--authorize-paper-agent")
    assert "error" in cli("start", *grant, "--agent-rule", "fixed", rc=1)
    assert "error" in cli("start", *grant, "--steps", "3", rc=1)
    mid = cli("start", *auth, "--clock", "replay")["mission_id"]
    assert "error" in cli("run", mid, *grant, "--synthetic", rc=1)
    assert cli("run", mid, *auth, "--synthetic", "--lose-reply", rc=2)["unknown"] == "submit"
    result = cli("run", mid, *auth, "--synthetic", "--limit", "42")
    assert result["recovered"] == 1 and result["fills"] == 4 and len(result["working"]) == 2
    assert cli("stop", mid, *grant)["cancelled"] == 2


def test_recovery_comparison_with_independent_daily_replay(tmp_path):
    script = Path(__file__).resolve().parents[1]/"examples"/"paper_missions.py"
    result = subprocess.run([sys.executable, script, "--output-dir", tmp_path, "--paper-account", "drill"],
                            capture_output=True, text=True, timeout=60, check=True)
    trial = json.loads(Path(result.stdout.strip()).read_text())["cases"]["constant"]
    assert trial["matched"] and trial["recovered"]["threshold_matches"] == 3
    assert trial["clean"]["recovered"] == 0 and trial["recovered"]["recovered"] == 1
