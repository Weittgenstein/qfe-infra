"""Host-only, single-file recovery of a local paper.v2 account at an externally pinned tip."""
from contextlib import closing, contextmanager
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from .account import Account
from .contract import AccountId, Conflict


def _path(root, account):
    name = TypeAdapter(AccountId).validate_python(account, strict=True)
    return Path(root).absolute()/(name+".sqlite3")


def _standalone(path):
    suffixes = ("-journal", "-wal", "-shm")
    if path.name.endswith(suffixes) or any(os.path.lexists(str(path)+tail) for tail in suffixes):
        raise Conflict("Account recovery requires a standalone SQLite file")


def _vacant(path):
    _standalone(path)
    if os.path.lexists(path):
        raise Conflict("Recovery cannot overwrite an existing file")


def _schema(db):
    return db.execute("SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name").fetchall()


@contextmanager
def _stage(source, target, account):
    """Copy one read transaction. Never expose an unverified or still-authorized live file."""
    _vacant(target)
    _standalone(source)
    if source.is_symlink() or not source.is_file():
        raise Conflict("Missing or indirect account source")
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        # The journal authenticates logical effects, not triggers, views or constraints.
        scratch = Account.create(folder, account)
        try:
            with closing(sqlite3.connect(source.as_uri()+"?mode=ro", uri=True)) as src, \
                    closing(sqlite3.connect(scratch.path)) as dst:
                src.execute("PRAGMA trusted_schema=OFF")
                src.execute("BEGIN")
                if (_schema(src) != _schema(dst) or src.execute("PRAGMA integrity_check").fetchall() != [("ok",)]):
                    raise Conflict("Invalid paper account schema or database")
                src.backup(dst)
        except sqlite3.DatabaseError as exc:
            raise Conflict("Cannot copy paper account") from exc
        _standalone(scratch.path)
        yield Account(folder, account)  # Reopen and replay the copy, including its origin and every effect.


def _publish(path, target):
    _standalone(path)
    with path.open("rb") as f:
        os.fsync(f.fileno())
    _vacant(target)
    try:
        target.hardlink_to(path)
    except FileExistsError:
        raise Conflict("Recovery target appeared during publication") from None
    directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def backup_account(root, account, destination) -> str:
    """Publish a private, read-only SQLite backup. Retain the journal tip independently."""
    source, target = _path(root, account), Path(destination).absolute()
    with _stage(source, target, account) as copy:
        checksum = copy.verify()
        copy.path.chmod(0o400)
        _publish(copy.path, target)
        return checksum


def restore_account(root, account, source, *, expected_checksum: str, as_of=None) -> dict:
    """Require an exact external tip. Expire or revoke old authority before atomic installation."""
    if type(expected_checksum) is not str or not re.fullmatch("[0-9a-f]{64}", expected_checksum):
        raise ValueError("Expected the latest trusted journal checksum")
    target = _path(root, account)
    with _stage(Path(source).absolute(), target, account) as copy:
        if copy.verify() != expected_checksum:
            raise Conflict("Backup does not match the latest trusted journal checksum")
        before = copy.status()
        beat = copy.heartbeat(as_of=as_of)
        final = copy.revoke(beat.state.mandate) if beat.state.mandate else beat
        state = final.state
        reason = None
        if before.mandate:
            if state.watermark >= before.mandate.expires_at:
                reason = "expired"
            elif state.supervision and state.supervision.late(state.watermark):
                reason = "supervisor_gap"
            else:
                reason = "revoked"
        if (state.mandate or state.working or state.used or state.stopped != before.stopped
                or state.supervision != before.supervision or state.balance != before.balance
                or state.last != before.last or state.members != before.members
                or any(n.kind != "cancelled" or n.reason != reason for n in final.notices)
                or tuple(n.client_id for n in final.notices) != tuple(o.client_id for o in before.working)):
            raise Conflict("Incomplete recovery fence")
        tip = copy.history()[-1]
        result = dict(account=account, backup_checksum=expected_checksum, checksum=tip.checksum,
                      entries=tip.number, seq=state.last.seq if state.last else 0,
                      watermark=state.watermark.isoformat(), stopped=state.stopped,
                      revoked=reason == "revoked", expired=reason == "expired",
                      supervisor_gap=reason == "supervisor_gap", cancel_reason=reason,
                      cancelled=len(final.notices))
        _publish(copy.path, target)
        return result
