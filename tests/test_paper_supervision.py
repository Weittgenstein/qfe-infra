from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import sqlite3

import pytest

from qfe_infra.paper import manage
from qfe_infra.paper.account import Account, Conflict, Tick, USD

START = datetime(2023, 1, 3, 14, tzinfo=timezone.utc)


def at(seconds):
    return START+timedelta(seconds=seconds)


def tick(seq, seconds):
    return Tick(seq=seq, kind="open" if seq % 2 else "close", at=at(seconds),
                received_at=at(seconds), prices=(("A", 2*USD),))


def pending(path, *, expiry=86401):
    a = Account.create(path, "test", clock="replay")
    a.advance(tick(1, 0))
    a.advance(tick(2, 10))
    a.supervise(60)
    permit = a.authorize("one", expires_at=at(expiry), max_orders=1, paper_orders=True)
    a.submit(permit, 2, {"A": 3})
    return a, permit


def test_renew_rotates_preserving_usage_pending_risk_and_restart(tmp_path):
    a, m = pending(tmp_path)
    with pytest.raises(PermissionError):
        a.renew(m, expires_at=at(100000), paper_orders=1)
    with pytest.raises(PermissionError):
        a.renew(m, expires_at=m.expires_at, paper_orders=True)
    for changed in (dict(key="wrong"), dict(max_orders=1000), dict(max_order_atoms=1), dict(task="new")):
        with pytest.raises(PermissionError):
            a.renew(m.model_copy(update=changed), expires_at=at(100000), paper_orders=True)
    new = a.renew(m, expires_at=at(100000), paper_orders=True)
    assert new.key != m.key
    b = Account(tmp_path, "test", expected_checksum=a.verify())
    assert b.status().mandate == new and b.status().working and b.status().used == 1
    with pytest.raises(PermissionError):
        b.revoke(m)
    with pytest.raises(PermissionError):
        b.submit(m, 2, {"A": 3})
    with pytest.raises(Conflict, match="Idempotency"):
        b.submit(new, 2, {"A": 3})
    assert len(b.status().working) == 1
    assert b.revoke(new).notices[0].reason == "revoked"
    with pytest.raises(PermissionError):
        b.renew(new, expires_at=at(110000), paper_orders=True)


def test_concurrent_renewals_exactly_one_succeeds(tmp_path):
    a, m = pending(tmp_path)

    def extend(_):
        try:
            return Account(tmp_path, "test").renew(m, expires_at=at(100000), paper_orders=True)
        except PermissionError:
            return None

    with ThreadPoolExecutor(2) as pool:
        issued = [r for r in pool.map(extend, range(2)) if r]
    assert issued == [a.status().mandate]
    assert sum(e.kind == "renew" for e in a.history()) == 1


@pytest.mark.parametrize("route", ["supervise", "renew", "submit", "heartbeat", "open"])
def test_first_contact_after_gap_fences_before_effect(tmp_path, route):
    a, m = pending(tmp_path, expiry=100000)
    now = at(86400) if route == "open" else at(130)
    if route == "supervise":
        a.supervise(60, as_of=now)
    elif route == "renew":
        with pytest.raises(PermissionError):
            a.renew(m, expires_at=at(110000), as_of=now, paper_orders=True)
    elif route == "submit":
        with pytest.raises(PermissionError):
            a.submit(m, 2, {"A": 3}, as_of=now)
    elif route == "heartbeat":
        a.heartbeat(as_of=now)
    else:
        a.advance(tick(3, 86400))
    assert a.history()[-1].receipt.notices[0].reason == "supervisor_gap"
    s = a.status()
    assert s.watermark == now and not s.mandate and not s.working and not s.balance.positions
    if route != "supervise":
        with pytest.raises(PermissionError):
            a.authorize("new", expires_at=at(120000), paper_orders=True)
        a.supervise(60, as_of=now)
    assert a.status().supervision.breaches == 1
    a.authorize("new", expires_at=at(120000), paper_orders=True)


def test_expiry_wins_at_boundary_even_on_denied_renewal(tmp_path):
    a, m = pending(tmp_path, expiry=130)
    with pytest.raises(PermissionError):
        a.renew(m, expires_at=at(1000), paper_orders=True, as_of=at(130))
    assert a.history()[-1].receipt.notices[0].reason == "expired"
    assert not a.status().mandate
    with pytest.raises(Conflict):
        a.supervise(60, as_of=at(129))


def test_schedule_retains_phase_and_before_opt_in_journal_format(tmp_path):
    a, _ = pending(tmp_path)
    with sqlite3.connect(a.path) as db:
        from qfe_infra.experiments.archive import canonical, digest
        initial = a.history()[0].receipt.state.model_dump(mode="json", exclude={"supervision"})
        assert db.execute("SELECT result FROM journal WHERE number=1").fetchone()[0] == digest(canonical(initial))
    for interval in (0, True, 86401):
        with pytest.raises(ValueError):
            a.supervise(interval)
    with pytest.raises(Conflict):
        a.supervise(61)
    assert a.supervise(60, as_of=at(69)).state.supervision.next_due == at(70)
    assert a.supervise(60, as_of=at(129)).state.supervision.next_due == at(130)
    result = a.supervise(60, as_of=at(251)).state.supervision
    assert (result.next_due, result.checks, result.missed, result.breaches) == (at(310), 3, 2, 1)


def test_wall_expiry_and_no_clock_override(tmp_path, monkeypatch):
    from qfe_infra.paper import account
    a = Account.create(tmp_path, "wall")
    monkeypatch.setattr(account, "_utc", lambda: START)
    a.supervise(5)
    m = a.authorize("one", expires_at=at(500), paper_orders=True)
    with pytest.raises(ValueError):
        a.supervise(5, as_of=at(11))
    monkeypatch.setattr(account, "_utc", lambda: at(10))
    assert not a.supervise(5).state.mandate
    with pytest.raises(PermissionError):
        a.renew(m, expires_at=at(900), paper_orders=True)


def test_management_cli(tmp_path):
    def cli(*args):
        return manage._operate(manage._parser().parse_args(["--root", str(tmp_path), "--account", "test", *args]))
    cli("create", "--clock", "replay")
    timer = cli("supervise", "--interval-seconds", "10", "--as-of", START.isoformat())
    assert timer["stale"] and timer["supervision"]["checks"] == 1
    auth = ["--task", "abc", "--allow-paper-orders", "--expires-at"]
    key = cli("authorize", *auth, at(60).isoformat())["key"]
    renewed = cli("renew", "--key", key, *auth, at(120).isoformat())
    assert renewed["ttl_seconds"] == 120 and renewed["key"] != key
    assert "key" not in json.dumps(cli("status"))
    assert cli("heartbeat", "--as-of", at(30).isoformat())["overdue"]


def test_multi_session_outage_and_disaster_restore():
    from qfe_infra.paper.drill import rehearse
    result = rehearse()
    assert result["notices"] == ["filled", "supervisor_gap", "revoked", "filled"]
    assert result["outage_sessions"] == 3 and result["breaches"] == 1
    assert result["restored_at"] == 12 and result["stopped"]
    assert result["missed"] >= 11 and result["external_confirmations"] == 0


def test_cli_backup_restore_has_no_implicit_reauthorization(tmp_path):
    def call(path, *args):
        return manage._operate(manage._parser().parse_args(["--root", str(path), "--account", "test", *args]))

    a, _ = pending(tmp_path)
    archive = str(tmp_path/"copy")
    anchor = call(tmp_path, "backup", "--archive", archive)["checksum"]
    assert anchor == a.verify()
    with pytest.raises(ValueError):
        call(tmp_path/"replacement", "restore", "--archive", archive)
    a.path.rename(tmp_path/"unavailable")
    result = call(tmp_path, "--expected-checksum", anchor, "restore", "--archive", archive)
    assert result["cancelled"] == 1 and result["revoked"]
    assert call(tmp_path, "status")["task"] is None
