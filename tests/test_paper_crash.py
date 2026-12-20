"""Lose the paper worker between independent broker and client commits."""
from datetime import timedelta
import subprocess
import sys

import pytest

from qfe_infra.mission_store import MissionStore
from qfe_infra.paper import operations
from qfe_infra.paper.broker import PaperBroker
from qfe_infra.paper.contract import Order
from qfe_infra.paper.feed import synthetic_stream


CRASH = """
import os, sys
from qfe_infra.paper import operations
from qfe_infra.paper.broker import PaperBroker
from qfe_infra.paper.feed import synthetic_stream

root, mid, point = sys.argv[1:]
method = "submit" if point in ("before", "after") else point
original = getattr(PaperBroker, method)

def interrupt(self, *args):
    if method == "advance" and args[0].seq != 23:
        return original(self, *args)
    if point == "before":
        os._exit(71)
    original(self, *args)
    os._exit(72)

setattr(PaperBroker, method, interrupt)
tape = list(synthetic_stream(seed=21401, periods=12))
operations.run(root, mid, tape[:23 if point == "advance" else 22], paper_account="demo")
if point == "halt":
    operations.stop(root, mid, paper_account="demo")
"""


def crash(root, point):
    mid = operations.start(root, grant=operations.Grant(account="demo", clock="replay"))
    child = subprocess.run([sys.executable, "-c", CRASH, str(root), mid, point], timeout=30)
    assert child.returncode == (71 if point == "before" else 72)
    store = MissionStore(root, mid)
    pending = store.load()["operation"]
    local = operations.status(root, mid)
    assert local["phase"] == "intent" and local["unknown"] == pending["kind"]
    assert local["steps"] == 1 and local["frame_count"] == 22
    assert not local["positions"] and not local["fees"] and not local["stopped"]
    return mid, PaperBroker(store.path/"paper.sqlite3", "demo"), local, pending


def observe(monkeypatch, *names):
    """Count calls, including any accidental replay hidden by broker idempotence."""
    calls = []

    def record(name, original):
        def wrapped(self, *args):
            calls.append((name, *args))
            return original(self, *args)
        return wrapped

    for name in names:
        monkeypatch.setattr(PaperBroker, name, record(name, getattr(PaperBroker, name)))
    return calls


@pytest.mark.parametrize("point", ["before", "after"])
def test_restart_queries_before_retrying_an_uncertain_submission(tmp_path, monkeypatch, point):
    mid, broker, local, op = crash(tmp_path, point)
    order = Order.model_validate(op["data"])
    assert op["kind"] == "submit" and local["order_count"] == 0 and local["submissions"] == 1
    assert broker.lookup(order.client_id) == (order if point == "after" else None)
    calls = observe(monkeypatch, "lookup", "submit")
    report = operations.run(tmp_path, mid, paper_account="demo")
    orders = broker.snapshot().orders
    assert calls[0] == ("lookup", order.client_id)
    assert len(orders) == 2 and orders[0] == order
    submits = [item for name, item in calls if name == "submit"]
    assert submits == list(orders if point == "before" else orders[1:])
    assert report["steps"] == 1 and report["working"] == [o.client_id for o in orders]
    assert report["unknown"] is None and report["recovered"] == int(point == "after")
    assert report["submissions"] == 1+len(submits)
    confirmed = operations.run(tmp_path, mid, paper_account="demo")
    assert confirmed["ledger_sha256"] == report["ledger_sha256"]
    assert [item for name, item in calls if name == "submit"] == submits


def test_uncertain_unapplied_submission_expires_without_resend(tmp_path, monkeypatch):
    mid, broker, local, _ = crash(tmp_path, "before")
    submits = observe(monkeypatch, "submit")
    later = broker.snapshot().frames[-1].at+timedelta(seconds=local["grant"]["max_age_seconds"]+1)
    report = operations.run(tmp_path, mid, as_of=later, paper_account="demo")
    assert report["stopped"] and report["halt_reason"] == "stale_pending"
    assert not submits and not broker.snapshot().orders and report["unknown"] is None


@pytest.mark.parametrize("point", ["advance", "halt"])
def test_restart_confirms_matching_or_halt_from_broker_without_resending(tmp_path, monkeypatch, point):
    mid, broker, local, op = crash(tmp_path, point)
    assert op["kind"] == point and len(local["working"]) == 2
    snapshot = broker.snapshot()
    assert snapshot.stopped == local["stop_requested"] == (point == "halt")
    calls = observe(monkeypatch, "submit", "advance", "halt")
    if point == "advance":
        assert len(snapshot.frames) == 23 and snapshot.frames[-1].model_dump(mode="json") == op["data"]
        # Re-delivery of the last opening should now be classified as a duplicate.
        again = list(synthetic_stream(seed=21401, periods=12))[22]
        report = operations.run(tmp_path, mid, [again], paper_account="demo")
        prices = dict(again.frame.prices)
        fees = sum(max(101, 2*abs(o.signed)) for o in snapshot.orders)
        outlay = sum(o.signed*prices[o.symbol] for o in snapshot.orders)
        assert report["frame_count"] == 23 and report["duplicates"] == report["recovered"] == 1
        assert report["fills"] == 2 and report["fees"] == fees
        assert report["positions"] == {o.symbol: o.signed for o in snapshot.orders}
        assert report["cash"] == snapshot.initial_cash-outlay-fees
    else:
        assert [u.reason for u in snapshot.updates[-2:]] == ["halted", "halted"]
        report = operations.stop(tmp_path, mid, paper_account="demo")
        assert report["status"] == "stopped" and report["stopped"] and report["cancelled"] == 2
        assert report["cash"] == snapshot.initial_cash and not report["fees"] and not report["fills"]
    assert not report["working"] and report["unknown"] is None
    restart = operations.run(tmp_path, mid, paper_account="demo")
    assert restart["ledger_sha256"] == report["ledger_sha256"] and broker.snapshot() == snapshot
    assert not calls
