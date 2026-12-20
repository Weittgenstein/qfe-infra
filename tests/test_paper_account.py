from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import shutil
import sqlite3
import subprocess
import sys

import pytest

from qfe_infra.paper import account
from qfe_infra.paper.account import Account, Conflict, Tick, USD
from qfe_infra.paper.market import Action, units

START = datetime(2024, 1, 2, 14, 30, tzinfo=timezone.utc)


def delivery(seq, prices=(("A", 10*USD), ("B", 25*USD)), **changes):
    at = START+timedelta(days=(seq-1)//2, hours=0 if seq % 2 else 6)
    return Tick(seq=seq, kind="open" if seq % 2 else "close", at=at, received_at=at,
                prices=prices, **changes)


def ready(root, n=2, **params):
    a = Account.create(root, "demo", clock="replay", **params)
    for i in range(1, n+1):
        a.advance(delivery(i))
    return a


def permit(a, task="first", seconds=100000, **limits):
    return a.authorize(task, expires_at=a.status().watermark+timedelta(seconds=seconds),
                       paper_orders=True, **limits)


def test_carry_history_across_grants_and_resume_at_the_open(tmp_path):
    a = ready(tmp_path, 22)
    assert a.status().mandate is None
    m = permit(a, max_orders=1)
    pending = a.submit(m, 22, {"A": 7})
    checksum = a.verify()
    b = Account(tmp_path, "demo", expected_checksum=checksum)
    assert b.submit(m, 22, {"A": 7}).duplicate
    assert b.status().used == 1
    with pytest.raises(Conflict):
        b.submit(m, 22, {"A": 8})
    filled = b.advance(delivery(23))
    assert filled.notices[0].client_id == pending.state.working[0].client_id
    assert filled.state.balance.cash == units("99928.99")
    assert a.status() == filled.state
    a.advance(delivery(24))
    with pytest.raises(PermissionError):
        a.submit(m, 24, {"B": 1})
    assert a.revoke(m).state.mandate is None
    second = permit(b, "second")
    with pytest.raises(PermissionError):
        a.submit(m, 22, {"A": 7})
    with pytest.raises(PermissionError):
        a.submit(m, 24, {"B": 1})
    b.submit(second, 24, {"B": 1})
    assert a.advance(delivery(25)).state.balance.positions == (("A", 7), ("B", 1))
    assert len([e for e in a.history() if e.kind == "submit"]) == 2
    assert a.verify() == b.verify()


def test_expire_before_open_then_handover_and_protect_after_stop(tmp_path):
    a = ready(tmp_path)
    m = permit(a, seconds=120)
    a.submit(m, 2, {"A": 10})
    receipt = a.advance(delivery(3))
    assert receipt.notices[0].reason == "expired" and not receipt.state.mandate
    a.advance(delivery(4))
    later = permit(a, task="later")
    a.submit(later, 4, {"A": 10})
    a.advance(delivery(5))
    a.advance(delivery(6))
    a.submit(later, 6, {"A": -10})
    assert a.stop().notices[0].reason == "halted"
    assert a.stop().duplicate
    with pytest.raises(PermissionError):
        permit(a)
    event = delivery(7, actions=(Action(symbol="A", numerator=2, dividend=units(".0075")),))
    receipt = a.advance(event)
    assert [n.kind for n in receipt.notices] == ["dividend", "split"]
    assert receipt.state.balance.cash == units("99899.065")
    assert receipt.state.balance.positions == (("A", 20),)
    assert a.advance(event).duplicate and a.status() == receipt.state
    assert Account(tmp_path, "demo").status().stopped


@pytest.mark.parametrize("route", ["duplicate", "denied", "heartbeat"])
def test_observed_expiration_cannot_be_rolled_back(tmp_path, route):
    a = ready(tmp_path)
    m = permit(a, seconds=60)
    if route == "duplicate":
        duplicate = delivery(2).model_copy(update={"received_at": m.expires_at})
        assert a.advance(duplicate).duplicate
    elif route == "denied":
        with pytest.raises(PermissionError):
            a.submit(m, 2, {"B": 2}, as_of=m.expires_at)
    else:
        a.submit(m, 2, {"B": 2})
        assert a.heartbeat(as_of=m.expires_at).notices[0].reason == "expired"
    assert a.status().mandate is None and a.status().watermark == m.expires_at
    with pytest.raises(PermissionError):
        a.submit(m, 2, {"B": 2})
    with pytest.raises(Conflict):
        a.heartbeat(as_of=delivery(2).at)


def test_host_authority_and_timing(tmp_path):
    a = ready(tmp_path)
    with pytest.raises(PermissionError):
        a.authorize("research", expires_at=START+timedelta(days=1), paper_orders=1)
    m = permit(a)
    with pytest.raises(PermissionError):
        permit(a)
    for changed in ({"key": "new"}, {"task": "new"}, {"account": "new"}, {"max_orders": 99}):
        with pytest.raises(PermissionError):
            a.submit(m.model_copy(update=changed), 2, {"B": 1})
    for seq in (1, 4):
        with pytest.raises(Conflict):
            a.submit(m, seq, {"B": 1})
    with pytest.raises(Conflict):
        a.submit(m, 2, {"B": 1}, as_of=delivery(2).at+timedelta(seconds=61))
    with pytest.raises(Conflict):
        a.submit(m, 2, {"B": 1})
    assert a.status().used == 0 and not a.status().working


def test_account_lifetime_not_limited_by_historical_size(tmp_path):
    a = ready(tmp_path, 514)
    assert Account(tmp_path, "demo").status().last.seq == 514
    assert a.advance(delivery(1)).duplicate
    with pytest.raises(Conflict):
        a.advance(delivery(1, prices=()))
    with pytest.raises(Conflict):
        a.advance(delivery(516))
    assert a.status().last.seq == 514


@pytest.mark.parametrize("orders,error", [
    ({"A": 0}, ValueError), ({"B": True}, ValueError), ({"B": 1.5}, ValueError),
    ({"MISSING": 1}, Conflict), ({"A": -1}, Conflict),
    ({"A": 4201}, PermissionError), ({"A": 4000, "B": 321}, PermissionError),
])
def test_closing_batch_is_atomic(tmp_path, orders, error):
    a = ready(tmp_path)
    m = permit(a)
    with pytest.raises(error):
        a.submit(m, 2, orders)
    assert not a.status().working and a.status().used == 0
    a.submit(m, 2, {"A": 1})


@pytest.mark.parametrize("cap,reason", [(42000, "notional_limit"), (90000, "exposure_limit")])
def test_gap_cannot_override_mandate(tmp_path, cap, reason):
    a = ready(tmp_path)
    a.submit(permit(a, max_order_atoms=cap*USD), 2, {"A": 4000})
    result = a.advance(delivery(3, prices=(("A", 20*USD),)))
    assert result.notices[0].reason == reason
    assert not result.state.balance.positions and result.state.balance.cash == 100_000*USD


def test_membership_and_suspension_rechecked_at_both_boundaries(tmp_path):
    a = ready(tmp_path, 1)
    a.advance(delivery(2, members=("B",)))
    m = permit(a, seconds=500000)
    with pytest.raises(PermissionError):
        a.submit(m, 2, {"A": 1})
    a.submit(m, 2, {"B": 1})
    assert a.advance(delivery(3, members=())).notices[0].reason == "not_member"
    a.advance(delivery(4))
    with pytest.raises(PermissionError):
        a.submit(m, 4, {"B": 1})
    a.advance(delivery(5))
    a.advance(delivery(6, members=("A",), suspended=("A",)))
    with pytest.raises(Conflict):
        a.submit(m, 6, {"A": 1})


def test_concurrent_duplicate_and_stop(tmp_path):
    a = ready(tmp_path)
    m = permit(a)
    b = Account(tmp_path, "demo")
    with ThreadPoolExecutor(2) as pool:
        replies = list(pool.map(lambda obj: obj.submit(m, 2, {"A": 1}), (a, b)))
        assert sum(r.duplicate for r in replies) == 1
        futures = pool.submit(a.stop), pool.submit(b.advance, delivery(3))
        reports = [f.result() for f in futures]
    assert sorted(n.kind for r in reports for n in r.notices) in (["cancelled"], ["filled"])
    assert a.status().stopped and not a.status().working and a.status() == b.status()


def test_rollback_or_modified_journal_detected(tmp_path):
    a = ready(tmp_path)
    permit(a)
    backup = shutil.copy(a.path, tmp_path/"backup")
    a.stop()
    tip = a.verify()
    shutil.copy(backup, a.path)
    with pytest.raises(Conflict):
        a.status()
    with pytest.raises(Conflict):
        Account(tmp_path, "demo", expected_checksum=tip)
    with sqlite3.connect(a.path) as db:
        db.execute("UPDATE journal SET notices='[1]' WHERE number=2")
    with pytest.raises(Conflict):
        Account(tmp_path, "demo")


def test_failed_publish_and_account_binding(tmp_path):
    a = ready(tmp_path)
    with pytest.raises(Conflict):
        Account.create(tmp_path, "demo")
    with pytest.raises(ValueError):
        Account(tmp_path, "../demo")
    with pytest.raises(Conflict):
        Account(tmp_path, "wrong")
    assert a.status().account == "demo"


def test_wall_mode_warms_without_mandate_and_cannot_rewind(tmp_path, monkeypatch):
    a = Account.create(tmp_path, "demo")
    now = START
    monkeypatch.setattr(account, "_utc", lambda: now)
    with pytest.raises(ValueError):
        a.advance(delivery(1), as_of=START)
    for i in range(1, 23):
        now = delivery(i).received_at
        a.advance(delivery(i))
    a.submit(permit(a), 22, {"A": 2})
    now = START
    with pytest.raises(Conflict):
        a.heartbeat()
    assert a.stop().notices[0].reason == "halted"


def test_persistent_cli_separate_processes(tmp_path):
    def cli(*flags, rc=0):
        proc = subprocess.run([sys.executable, "-m", "qfe_infra.paper.manage", "--root", tmp_path,
                               "--account", "test", *flags], timeout=30, capture_output=True, text=True)
        assert proc.returncode == rc, proc.stderr
        return json.loads(proc.stdout)

    stream = tmp_path/"quotes.jsonl"
    stream.write_text("".join(delivery(i).model_dump_json()+"\n" for i in (1, 2, 3, 4)))
    anchor = cli("create", "--clock", "replay")["checksum"]
    assert cli("advance", "--input", stream, "--limit", "2")["seq"] == 2
    key = cli("authorize", "--task", "m", "--allow-paper-orders",
              "--expires-at", "2024-01-05T12:00:00Z")["key"]
    cmd = ("submit", "--task", "m", "--close-seq", "2", "--key", key, "--changes")
    assert "error" in cli(*cmd, '{"A":1,"A":2}', rc=1)
    assert len(cli(*cmd, '{"A":7}')["working"]) == 1
    assert cli(*cmd, '{"A":7}')["duplicate"]
    result = cli("--expected-checksum", anchor, "advance", "--input", stream)
    assert result["positions"] == {"A": 7} and result["duplicates"] == 2
    assert result["fees_usd"] == "1.010000000000"
    assert cli("revoke", "--task", "m", "--key", key)["task"] is None
    assert cli("stop")["stopped"] and "key" not in cli("verify")
