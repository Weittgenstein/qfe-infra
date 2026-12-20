from datetime import datetime, timedelta, timezone
from itertools import islice
import json
import subprocess
import sys

import pytest

from qfe_infra.accounts import sleeves
from qfe_infra.experiments.registry import ExperimentBusy
from qfe_infra.mission_store import MissionStore
from qfe_infra.paper import operations as op
from qfe_infra.paper.broker import PaperBroker
from qfe_infra.paper.contract import Disconnected, Order
from qfe_infra.paper.feed import Delivery, read_stream, synthetic_stream


FEED = tuple(synthetic_stream())
ACCOUNT = "unit_test"


def begin(path, rule="fixed", **limits):
    return op.start(path, grant=op.Grant(account=ACCOUNT, clock="replay", **limits), rule=rule)


def run(path, mid, events=(), **options):
    return op.run(path, mid, events, paper_account=ACCOUNT, **options)


def connection(path, mid):
    return PaperBroker(MissionStore(path, mid).path/"paper.sqlite3", ACCOUNT)


@pytest.mark.parametrize("rule", ["fixed", "minimum", "reduce", "expand"])
def test_matched_phase21d_and_duplicate_stream(tmp_path, rule):
    mid = begin(tmp_path, rule)
    r = run(tmp_path, mid, FEED)
    reference = sleeves.replay(sleeves.synthetic(periods=22), lambda ctx: rule)
    expected = sleeves.metrics(reference)
    assert r["steps"] == 3 and not r["working"] and r["phase"] == "waiting"
    assert r["nav"] == expected["nav"] and r["fees"] == expected["fees"]
    assert r["order_count"] == len(reference.orders)
    if rule == "expand":
        assert r["alerts"] == {"gross_limit": 3} and not r["submissions"]
    repeated = run(tmp_path, mid, FEED)
    assert repeated["ledger_sha256"] == r["ledger_sha256"]
    assert repeated["duplicates"] == 44 and repeated["submissions"] == r["submissions"]
    assert op.status(tmp_path, mid)["steps"] == 3
    assert json.loads((MissionStore(tmp_path, mid).path/"confirmed.json").read_text()) == (
        connection(tmp_path, mid).snapshot().model_dump(mode="json"))


def test_lost_ack_actual_process_replay_and_stop(tmp_path):
    mid = begin(tmp_path)
    stream = iter(FEED)
    a = run(tmp_path, mid, stream, process=True, lose_reply=True)
    assert a["unknown"] == "submit" and a["phase"] == "disconnected"
    assert a["steps"] == a["submissions"] == 1 and a["order_count"] == 0
    first, = connection(tmp_path, mid).snapshot().orders
    b = run(tmp_path, mid, islice(stream, 1), process=True)
    assert b["fills"] == 2 and not b["working"] and b["recovered"] == 1
    assert b["submissions"] == b["order_count"] == 2 and b["frame_count"] == 23
    assert connection(tmp_path, mid).snapshot().orders[0] == first
    stopped = op.stop(tmp_path, mid, paper_account=ACCOUNT)
    assert stopped["stopped"] and stopped["positions"] == b["positions"]
    assert run(tmp_path, mid, stream) == stopped


def test_stopping_unknown_never_issues_remainder(tmp_path):
    mid = begin(tmp_path)
    lost = run(tmp_path, mid, FEED, process=True, lose_reply=True)
    assert lost["unknown"] == "submit"
    stopped = op.stop(tmp_path, mid, paper_account=ACCOUNT)
    assert stopped["stopped"] and stopped["submissions"] == stopped["order_count"] == stopped["cancelled"] == 1
    assert stopped["cash"] == 10_000_000 and not stopped["working"] and not stopped["unknown"]
    assert op.stop(tmp_path, mid, paper_account=ACCOUNT) == stopped


def test_partial_and_gap_feed_actual_fills_to_next_decision(tmp_path):
    mid = begin(tmp_path, "minimum")
    run(tmp_path, mid, FEED[:22])
    broker = connection(tmp_path, mid)
    first, second = broker.snapshot().orders
    event = FEED[22]
    opening = event.frame.model_copy(update={"capacity": tuple(sorted([(first.symbol, 2), (second.symbol, 0)]))})
    a = run(tmp_path, mid, [Delivery(frame=opening, received_at=event.received_at)])
    assert a["positions"] == {first.symbol: 2} and a["fees"] == 101 and a["cancelled"] == 2
    b = run(tmp_path, mid, FEED[23:])
    assert b["phase"] == "waiting" and b["steps"] == 3 and b["fills"] > 1
    assert broker.snapshot().cash == b["cash"]


def test_stream_stale_gap_delayed_duplicate_and_invalid(tmp_path):
    mid = begin(tmp_path)
    assert run(tmp_path, mid, [FEED[1]])["last_event"] == "gap"
    # The missing open has aged out by the time the close arrives.
    assert run(tmp_path, mid, [FEED[0]])["last_event"] == "stale"
    mid = begin(tmp_path)
    first = run(tmp_path, mid, [FEED[0]])
    tomorrow = datetime.now(timezone.utc)+timedelta(days=1)
    assert run(tmp_path, mid, [Delivery(frame=FEED[1].frame, received_at=tomorrow)])["last_event"] == "future"
    bad = FEED[0].frame.model_copy(update={"prices": (("A", 10),)})
    assert run(tmp_path, mid, [Delivery(frame=bad, received_at=bad.at)])["last_event"] == "conflict"
    stale = FEED[1].frame.at+timedelta(seconds=61)
    result = run(tmp_path, mid, [FEED[1]], as_of=stale)
    assert result["stale"] and result["last_event"] == "stale"
    assert result["ledger_sha256"] == first["ledger_sha256"]
    assert run(tmp_path, mid, [FEED[0]])["stale"]
    with pytest.raises(ValueError):
        run(tmp_path, mid, as_of=FEED[0].received_at)
    with pytest.raises(ValueError, match="backwards"):
        op.status(tmp_path, mid, as_of=FEED[0].received_at)
    path = tmp_path/"broken.jsonl"
    path.write_text("{")
    assert run(tmp_path, mid, read_stream(path))["last_event"] == "malformed_stream"
    assert op.status(tmp_path, mid)["frame_count"] == 1


def test_wall_clock_and_account_binding(tmp_path):
    mid = op.start(tmp_path, grant=op.Grant(account=ACCOUNT))
    with pytest.raises(ValueError):
        run(tmp_path, mid, FEED, as_of=FEED[0].received_at)
    for account in (None, "research", True):
        with pytest.raises(PermissionError):
            op.run(tmp_path, mid, FEED, paper_account=account)
        with pytest.raises(PermissionError):
            op.stop(tmp_path, mid, paper_account=account)
    assert run(tmp_path, mid, FEED)["last_event"] == "stale"
    assert not connection(tmp_path, mid).snapshot().frames


@pytest.mark.parametrize("limit,reason", [
    (dict(max_frames=21), "frame_limit"), (dict(max_orders=1), "order_limit"),
    (dict(max_submissions=1), "submission_limit"), (dict(max_order_cents=1), "notional_limit")
])
def test_limits_apply_before_partial_submission(tmp_path, limit, reason):
    mid = begin(tmp_path, **limit)
    result = run(tmp_path, mid, FEED)
    assert result["stopped"] and result["halt_reason"] == reason and not result["order_count"]


def test_no_retry_with_stale_or_expired_grant(tmp_path, monkeypatch):
    def missing(self, order):
        raise Disconnected()
    mid = begin(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(PaperBroker, "submit", missing)
        r = run(tmp_path, mid, FEED)
    assert r["unknown"] == "submit" and not connection(tmp_path, mid).snapshot().orders
    r = run(tmp_path, mid, as_of=FEED[21].received_at+timedelta(seconds=120))
    assert r["stopped"] and r["halt_reason"] == "stale_pending" and not r["order_count"]
    mid = begin(tmp_path)
    run(tmp_path, mid, FEED[:22])
    later = op.time()+4000
    monkeypatch.setattr(op, "time", lambda: later)
    result = run(tmp_path, mid, FEED[22:])
    assert result["halt_reason"] == "expired" and result["cancelled"] == 2 and not result["fills"]


def test_stop_races_busy_client(tmp_path):
    mid = begin(tmp_path)
    run(tmp_path, mid, FEED[:22])
    with MissionStore(tmp_path, mid).writer():
        with pytest.raises(ExperimentBusy):
            run(tmp_path, mid)
        signal = op.stop(tmp_path, mid, paper_account=ACCOUNT)
        assert signal["stop_requested"] and not signal["stopped"]
        assert connection(tmp_path, mid).snapshot().stopped
    result = run(tmp_path, mid, FEED[22:])
    assert result["stopped"] and result["cancelled"] == 2 and not result["fills"]


def test_foreign_order_quarantines_account(tmp_path):
    mid = begin(tmp_path)
    run(tmp_path, mid, FEED[:2])
    broker = connection(tmp_path, mid)
    broker.submit(Order(client_id="foreign", symbol="A", frame_seq=2, signed=1))
    result = run(tmp_path, mid, FEED[2:])
    assert result["phase"] == "blocked" and result["halt_reason"] == "reconciliation_failed"
    assert result["order_count"] == 0 and broker.snapshot().stopped
    assert run(tmp_path, mid)["phase"] == "blocked"


def test_cli_restart_with_independent_broker(tmp_path):
    def cli(*args, rc=0):
        p = subprocess.run([sys.executable, "-m", "qfe_infra.paper", "--root", tmp_path, *args],
                           capture_output=True, text=True, timeout=25)
        assert p.returncode == rc, p.stderr
        return json.loads(p.stdout)
    grant = ("--paper-account", ACCOUNT)
    mid = cli("start", *grant, "--clock", "replay")["mission_id"]
    a = cli("run", mid, *grant, "--synthetic", "--lose-reply", rc=2)
    assert a["phase"] == "disconnected" and cli("status", mid, rc=2)["unknown"] == "submit"
    b = cli("run", mid, *grant, "--synthetic")
    assert b["fills"] == 6 and b["duplicates"] == 22
    assert cli("stop", mid, *grant)["stopped"]
