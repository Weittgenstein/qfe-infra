from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import stat

import pytest

from qfe_infra.paper.account import Account, Conflict, Tick, USD
from qfe_infra.paper.recovery import backup_account, restore_account


def tick(seq):
    at = datetime(2024, 1, 2, 14, tzinfo=timezone.utc) + timedelta(days=(seq-1)//2, hours=6*(1-seq%2))
    return Tick(seq=seq, kind="open" if seq % 2 else "close", at=at, received_at=at,
                prices=(("A", 10*USD), ("B", 5*USD)), members=("A", "B"))


def funded(root):
    account = Account.create(root, "desk", clock="replay")
    for seq in (1, 2):
        account.advance(tick(seq))
    grant = account.authorize("first", expires_at=tick(5).at, paper_orders=True)
    account.submit(grant, 2, {"A": 7})
    account.advance(tick(3))
    account.advance(tick(4))
    account.submit(grant, 4, {"A": -1, "B": 4})
    return account, grant


def test_back_up_verify_replay_and_reauthorize_without_restoring_old_orders(tmp_path):
    account, grant = funded(tmp_path)
    renewed = account.renew(grant, expires_at=tick(6).at, paper_orders=True)
    history = account.history()
    old = history[-1].receipt.state
    backup = tmp_path/"archive"/"current"
    checksum = backup_account(tmp_path, "desk", backup)
    assert checksum == history[-1].checksum == account.verify()
    assert old.used == 3 and len(old.working) == 2 and old.mandate == renewed
    assert account.status() == old
    assert stat.S_IMODE(backup.stat().st_mode) == 0o400
    original = backup.read_bytes()
    account.path.unlink()
    result = restore_account(tmp_path, "desk", backup, expected_checksum=checksum)
    assert backup.read_bytes() == original
    assert stat.S_IMODE(account.path.stat().st_mode) == 0o600
    assert result["checksum"] == account.verify() != result["backup_checksum"] == checksum
    assert result["seq"] == 4 and result["entries"] == len(history)+2
    assert result["revoked"] and result["cancelled"] == 2 and not result["stopped"]
    assert grant.key not in json.dumps(result) and renewed.key not in json.dumps(result)
    events = account.history()
    assert events[:-2] == history and [e.kind for e in events[-2:]] == ["heartbeat", "revoke"]
    assert [n.client_id for n in events[-1].receipt.notices] == [o.client_id for o in old.working]
    assert account.status() == old.model_copy(update={"mandate": None, "working": (), "used": 0})
    with pytest.raises(PermissionError):
        account.submit(renewed, 4, {"A": -1, "B": 4})
    new = account.authorize("second", expires_at=tick(7).at, paper_orders=True)
    with pytest.raises(Conflict):
        account.submit(new, 4, {"A": -1, "B": 4})
    assert account.advance(tick(4)).duplicate
    assert not account.advance(tick(5)).notices
    assert account.status().balance.positions == (("A", 7),)
    account.advance(tick(6))
    account.submit(new, 6, {"B": 1})
    assert account.status().used == 1


@pytest.mark.parametrize("reason", ["expired", "supervisor_gap"])
def test_heartbeat_precedes_revoke_preserving_supervision(tmp_path, reason):
    account, grant = funded(tmp_path)
    schedule = account.supervise(60).state.supervision
    archive = tmp_path/"archive"
    checksum = backup_account(tmp_path, "desk", archive)
    account.path.unlink()
    now = grant.expires_at if reason == "expired" else schedule.next_due+timedelta(seconds=60)
    result = restore_account(tmp_path, "desk", archive, expected_checksum=checksum, as_of=now)
    assert result[reason] and not result["revoked"] and result["cancel_reason"] == reason
    assert result["cancelled"] == 2 and result["watermark"] == now.isoformat()
    assert account.status().supervision == schedule
    entry = account.history()[-1]
    assert entry.kind == "heartbeat" and [n.reason for n in entry.receipt.notices] == [reason]*2
    with pytest.raises(PermissionError):
        account.authorize("next", expires_at=tick(7).at, paper_orders=True)
    assert account.supervise(60).state.supervision.breaches == 1


def test_exact_tip_not_an_ancestor_and_stop_remains_permanent(tmp_path):
    account, _ = funded(tmp_path)
    first, last = tmp_path/"active", tmp_path/"stopped"
    older = backup_account(tmp_path, "desk", first)
    account.stop()
    current = backup_account(tmp_path, "desk", last)
    account.path.unlink()
    for archive, digest in [(first, current), (last, older), (last, None), (last, ""), (last, "0"*64)]:
        with pytest.raises(ValueError, match="checksum"):
            restore_account(tmp_path, "desk", archive, expected_checksum=digest)
        assert not account.path.exists()
    result = restore_account(tmp_path, "desk", last, expected_checksum=current)
    assert result["stopped"] and result["cancelled"] == 0 and result["cancel_reason"] is None
    with pytest.raises(PermissionError):
        account.authorize("next", paper_orders=True, expires_at=tick(6).at)
    assert account.advance(tick(5)).state.stopped


def test_no_overwrite_alias_or_cross_account(tmp_path):
    account, _ = funded(tmp_path)
    path = tmp_path/"saved"
    tip = backup_account(tmp_path, "desk", path)
    alias = tmp_path/"alias"
    alias.symlink_to(path)
    for dest in (path, alias, account.path, Path(str(account.path)+"-journal")):
        with pytest.raises(Conflict):
            backup_account(tmp_path, "desk", dest)
    with pytest.raises(Conflict):
        restore_account(tmp_path, "desk", path, expected_checksum=tip)
    assert account.verify() == tip
    account.path.unlink()
    with pytest.raises(Conflict):
        restore_account(tmp_path, "other", path, expected_checksum=tip)
    with pytest.raises(Conflict):
        restore_account(tmp_path, "desk", alias, expected_checksum=tip)
    account.path.symlink_to(tmp_path/"absent")
    with pytest.raises(Conflict):
        restore_account(tmp_path, "desk", path, expected_checksum=tip)
    assert not (tmp_path/"other.sqlite3").exists() and account.path.is_symlink()


@pytest.mark.parametrize("suffix", ["-wal", "-shm", "-journal"])
@pytest.mark.parametrize("side", ["source", "target"])
def test_reject_orphan_sqlite_files(tmp_path, suffix, side):
    account, _ = funded(tmp_path)
    archive = tmp_path/"saved"
    checksum = backup_account(tmp_path, "desk", archive)
    account.path.unlink()
    leftover = Path(str(archive if side == "source" else account.path)+suffix)
    leftover.touch()
    with pytest.raises(Conflict, match="standalone"):
        restore_account(tmp_path, "desk", archive, expected_checksum=checksum)
    assert not account.path.exists() and leftover.is_file()


@pytest.mark.parametrize("mutation", ["UPDATE journal SET notices='[1]' WHERE number=2",
                                      "UPDATE head SET state='{}'", "CREATE TABLE foreign_data(i)"])
def test_tampered_source_never_installed(tmp_path, mutation):
    account, _ = funded(tmp_path)
    archive = tmp_path/"saved"
    checksum = backup_account(tmp_path, "desk", archive)
    account.path.unlink()
    archive.chmod(0o600)
    with closing(sqlite3.connect(archive)) as db, db:
        db.execute(mutation)
    with pytest.raises(Conflict):
        restore_account(tmp_path, "desk", archive, expected_checksum=checksum)
    assert list(tmp_path.iterdir()) == [archive]


def test_clock_gates_and_failure_before_publication(tmp_path, monkeypatch):
    account, _ = funded(tmp_path)
    archive = tmp_path/"saved"
    checksum = backup_account(tmp_path, "desk", archive)
    account.path.unlink()
    with pytest.raises(Conflict, match="clock"):
        restore_account(tmp_path, "desk", archive, expected_checksum=checksum, as_of=tick(3).at)
    assert not account.path.exists()

    def fail(self, mandate):
        assert not account.path.exists()
        raise OSError("interrupted before fence")

    monkeypatch.setattr(Account, "revoke", fail)
    with pytest.raises(OSError):
        restore_account(tmp_path, "desk", archive, expected_checksum=checksum)
    assert list(tmp_path.iterdir()) == [archive]


def test_wall_clock_cannot_be_overridden(tmp_path):
    account = Account.create(tmp_path, "desk")
    archive = tmp_path/"saved"
    checksum = backup_account(tmp_path, "desk", archive)
    account.path.unlink()
    with pytest.raises(ValueError, match="wall clock"):
        restore_account(tmp_path, "desk", archive, expected_checksum=checksum, as_of=tick(1).at)
    assert not account.path.exists()
    result = restore_account(tmp_path, "desk", archive, expected_checksum=checksum)
    assert result["watermark"] and result["seq"] == 0


def test_racing_restores_never_replace_each_other(tmp_path):
    account, _ = funded(tmp_path)
    archive = tmp_path/"saved"
    checksum = backup_account(tmp_path, "desk", archive)
    account.path.unlink()

    def restore(seconds):
        try:
            return restore_account(tmp_path, "desk", archive, expected_checksum=checksum,
                                   as_of=tick(4).at+timedelta(seconds=seconds))
        except Conflict:
            return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(restore, (1, 2)))
    winner, = [result for result in results if result]
    assert winner["checksum"] == account.verify() and not account.status().mandate
