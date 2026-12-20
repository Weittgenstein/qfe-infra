"""Local, mission-scoped dispatch over the Phase 13 registry."""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import re
import sqlite3
from time import monotonic

from pydantic import ValidationError

from ..experiments import Registry, declare_family
from ..experiments.archive import digest
from ..experiments.registry import ExperimentBusy
from .contract import (OPERATIONS, Attempt, Caller, Declare, Mission, Receipt, Replay,
                       Result, Run, Show, VERSION)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, caller TEXT NOT NULL,
    operation TEXT NOT NULL, request_id TEXT, action_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
    elapsed_ms REAL, experiment_id TEXT, result_hash TEXT
);
CREATE TABLE IF NOT EXISTS actions (
    id TEXT PRIMARY KEY, signature TEXT NOT NULL, operation TEXT NOT NULL,
    experiment_id TEXT, result TEXT, result_hash TEXT
);
CREATE TABLE IF NOT EXISTS recovery (
    event_id INTEGER PRIMARY KEY, signature TEXT NOT NULL, receipt TEXT, checksum TEXT
);
"""
_RETRYABLE = {"busy", "timeout", "interrupted"}


class _Reject(Exception):
    """Only fixed error codes cross the tool boundary."""


def _attempt(row):
    outcome = row["outcome"] or {}
    reason = None
    if row["status"] == "failed":
        reason = outcome.get("reason", "")
        if not re.fullmatch(r"Insufficient (train|validation) Rank IC dates: \d+ < \d+", reason):
            reason = "trial_failed"
    return Attempt(**{k: row[k] for k in ("id", "number", "mode", "status", "reference_id",
                                          "matched", "outcome_hash")},
                   daily_sha256=outcome.get("daily_sha256"), metrics=outcome.get("metrics"),
                   reason=reason)


def _summary(registry, key, attempts=None, *, replay=False):
    spec = registry.describe(key)
    history = registry.history(key)
    # The original outcomes determine completion, even when a replay is interrupted.
    outcomes = {r["number"]: r["status"] for r in history
                if r["mode"] != "replay" and r["status"] in ("succeeded", "failed")}
    count = len(spec["trials"])
    pending = [i for i in range(1, count + 1) if i not in outcomes]
    shown = history if attempts is None else attempts
    matched = (len(shown) == count and all(r["matched"] for r in shown)) if replay else None
    statuses = list(outcomes.values())
    return Result(experiment_id=key, input_sha256=spec["input_sha256"],
                  package_sha256=spec["revision"]["package_sha256"], **spec["split"],
                  round_trip_bps=spec["costs"]["round_trip_bps"], trials=spec["trials"],
                  pending=pending, complete=not pending, succeeded=statuses.count("succeeded"),
                  failed=statuses.count("failed"),
                  attempts=[_attempt(row) for row in shown], replay_matched=matched)


def _verified(data, expected):
    result = Result.model_validate_json(data)
    if digest(result.model_dump()) != expected:
        raise _Reject("integrity_error")
    return result


class LabTools:
    """The host binds caller, policy and a private storage root outside all requests."""

    def __init__(self, root, *, mission: Mission, caller: Caller):
        self.mission = mission
        self.caller = caller
        self._root = Path(root) / digest(mission.mission_id)
        self._root.mkdir(parents=True, exist_ok=True)
        self._journal = self._root / "lab.sqlite3"
        with closing(sqlite3.connect(self._journal)) as db:
            db.executescript(_SCHEMA)

    @property
    def permissions(self):
        return self.mission.permissions & self.caller.permissions

    def describe(self):
        """Return deterministic JSON Schemas for operations visible to this caller."""
        return dict(version=VERSION, limits=self.mission.model_dump(exclude={"permissions"}),
                    operations=[dict(name=name, permission=name, effect=effect,
                                     description=model.__doc__, input_schema=model.model_json_schema())
                                for name, (model, effect) in OPERATIONS.items() if name in self.permissions],
                    output_schema=Receipt.model_json_schema())

    def events(self):
        """Host audit view. Never an agent operation."""
        with closing(sqlite3.connect(self._journal)) as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute("SELECT * FROM events ORDER BY id")]

    def call(self, payload: dict) -> Receipt:
        start = monotonic()
        raw = payload if type(payload) is dict else {}
        name = raw.get("operation")
        if type(name) is not str or name not in (*OPERATIONS, "open_holdout", "paper_order"):
            name = "unknown"
        request_id = raw.get("request_id")
        if type(request_id) is not str or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", request_id):
            request_id = None
        with closing(sqlite3.connect(self._journal)) as db:
            with db:
                event = db.execute("""INSERT INTO events(created_at, caller, operation, request_id)
                                      VALUES (?, ?, ?, ?)""", (datetime.now(timezone.utc).isoformat(),
                                                               self.caller.caller_id, name, request_id)).lastrowid
            result, error, cached = None, None, False
            try:
                if name == "unknown":
                    raise _Reject("invalid_request")
                if name not in self.permissions:
                    raise _Reject("denied")
                if event > self.mission.max_calls:
                    raise _Reject("budget_exhausted")
                try:
                    request = OPERATIONS[name][0].model_validate(raw)
                except ValidationError:
                    raise _Reject("invalid_request") from None
                with db:
                    db.execute("INSERT INTO recovery(event_id, signature) VALUES (?, ?)",
                               (event, digest(request.model_dump())))
                deadline = start + self.mission.timeout_seconds
                result, cached = self._dispatch(db, event, request, deadline)
            except _Reject as exc:
                error = exc.args[0]
            except ExperimentBusy:
                error = "busy"
            except (ValueError, KeyError):
                error = "integrity_error"
            except Exception:
                error = "internal_error"
            except BaseException:
                with db:
                    db.execute("UPDATE events SET status='interrupted' WHERE id=?", (event,))
                raise
            elapsed = (monotonic() - start) * 1000
            key = result.experiment_id if result else None
            fingerprint = digest(result.model_dump()) if result else None
            with db:
                db.execute("""UPDATE events SET status=?, elapsed_ms=?, experiment_id=?, result_hash=?
                              WHERE id=?""", (error or ("cached" if cached else "ok"), elapsed,
                                              key, fingerprint, event))
                started, used = db.execute("""SELECT attempts, (SELECT sum(attempts) FROM events)
                                               FROM events WHERE id=?""", (event,)).fetchone()
                receipt = Receipt(event_id=event, mission_id=self.mission.mission_id, caller_id=self.caller.caller_id,
                                  operation=name, request_id=request_id, status="error" if error else "ok",
                                  error=error, retryable=error in _RETRYABLE, cached=cached, calls_used=event,
                                  attempts_used=used, attempts_started=started, elapsed_ms=elapsed, result=result)
                self._save_receipt(db, receipt)
            return receipt

    @staticmethod
    def _save_receipt(db, receipt):
        db.execute("UPDATE recovery SET receipt=?,checksum=? WHERE event_id=?",
                   (receipt.model_dump_json(), digest(receipt.model_dump()), receipt.event_id))

    def recover(self, payload):
        """Exclusive host recovery of the last intent. Never dispatch an operation here."""
        name = payload["operation"]
        if name not in self.permissions:
            raise ValueError("Unauthorized recovery")
        request = OPERATIONS[name][0].model_validate(payload)
        with closing(sqlite3.connect(self._journal)) as db, db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""SELECT e.*, r.signature, r.receipt, r.checksum
                                 FROM events e LEFT JOIN recovery r ON r.event_id=e.id
                                 WHERE e.caller=? AND e.request_id=?""",
                              (self.caller.caller_id, request.request_id)).fetchall()
            if not rows:
                return None
            if len(rows) != 1 or rows[0]["signature"] != digest(request.model_dump()):
                raise ValueError("Ambiguous or mismatched request")
            event = rows[0]
            if event["receipt"]:
                receipt = Receipt.model_validate_json(event["receipt"])
                if digest(receipt.model_dump()) != event["checksum"]:
                    raise ValueError("Corrupt receipt")
                return receipt
            # A process may die after committing the action but before closing its audit event.
            action = db.execute("SELECT * FROM actions WHERE id=?", (event["action_id"],)).fetchone()
            if (event["status"] != "pending" or not action or isinstance(request, Show)
                    or action["signature"] != digest(request.model_dump(exclude={"request_id"}))
                    or action["id"] != digest([self.mission.mission_id, request.idempotency_key])):
                raise ValueError("Unresolved tool effect")
            if action["result"]:
                try:
                    result = _verified(action["result"], action["result_hash"])
                except _Reject:
                    raise ValueError("Corrupt action result") from None
            elif isinstance(request, (Run, Replay)):
                # The registry is separate from the tool journal. A complete batch can
                # survive a crash before its serialized Lab result is cached.
                registry = Registry(self._root)
                replay = isinstance(request, Replay)
                attempts = registry.completed_batch(request.experiment_id, action["id"], replay=replay,
                                                    limit=None if replay else request.limit)
                if len(attempts) != event["attempts"]:
                    raise ValueError("Batch charge mismatch")
                result = _summary(registry, request.experiment_id, attempts, replay=replay)
                db.execute("UPDATE actions SET experiment_id=?, result=?, result_hash=? WHERE id=?",
                           (result.experiment_id, result.model_dump_json(), digest(result.model_dump()), action["id"]))
            else:
                raise ValueError("Unresolved declaration")
            used, = db.execute("SELECT sum(attempts) FROM events").fetchone()
            receipt = Receipt(event_id=event["id"], mission_id=self.mission.mission_id, caller_id=event["caller"],
                              request_id=request.request_id, operation=name, status="ok", error=None, retryable=False,
                              cached=False, calls_used=event["id"], attempts_used=used, attempts_started=event["attempts"],
                              elapsed_ms=0., result=result)
            db.execute("UPDATE events SET status='ok', experiment_id=?, result_hash=? WHERE id=?",
                       (result.experiment_id, digest(result.model_dump()), event["id"]))
            self._save_receipt(db, receipt)
            return receipt

    def _dispatch(self, db, event, request, deadline):
        if monotonic() >= deadline:
            raise _Reject("timeout")
        if not isinstance(request, Declare):
            # A digest alone is not authority, even if an unrelated registry exists on disk.
            allowed = db.execute("""SELECT 1 FROM actions WHERE operation='declare' AND experiment_id=?""",
                                 (request.experiment_id,)).fetchone()
            if not allowed:
                raise _Reject("denied")
        if isinstance(request, Show):
            return _summary(Registry(self._root), request.experiment_id), False

        action = digest([self.mission.mission_id, request.idempotency_key])
        signature = digest(request.model_dump(exclude={"request_id"}))
        with db:
            db.execute("UPDATE events SET action_id=? WHERE id=?", (action, event))
            db.execute("""INSERT INTO actions(id, signature, operation) VALUES (?, ?, ?)
                          ON CONFLICT(id) DO NOTHING""", (action, signature, request.operation))
            saved, data, checksum = db.execute(
                "SELECT signature, result, result_hash FROM actions WHERE id=?", (action,)).fetchone()
        if saved != signature:
            raise _Reject("key_conflict")
        if data is not None:
            return _verified(data, checksum), True

        def admit_attempt():
            if monotonic() >= deadline:
                raise _Reject("timeout")
            # Reserve atomically before starting work. Even a killed attempt consumes its slot.
            with db:
                charged = db.execute("""UPDATE events SET attempts=attempts+1 WHERE id=?
                                        AND (SELECT sum(attempts) FROM events) < ?""",
                                     (event, self.mission.max_attempts))
                if not charged.rowcount:
                    raise _Reject("budget_exhausted")

        registry = Registry(self._root)
        if isinstance(request, Declare):
            if len(request.factors) * len(request.horizons) > self.mission.max_trials:
                raise _Reject("budget_exhausted")
            try:
                key = declare_family(registry, hypothesis=request.hypothesis, factors=request.factors,
                                     horizons=request.horizons, embargo=request.embargo,
                                     round_trip_bps=request.round_trip_bps,
                                     seed=int(request.dataset.split("_")[1]))
            except (KeyError, ValueError):
                raise _Reject("invalid_request") from None
            result = _summary(registry, key, [])
        else:
            key = request.experiment_id
            replay = isinstance(request, Replay)
            if replay and not _summary(registry, key, []).complete:
                raise _Reject("incomplete")
            attempts = registry.run_batch(key, action, replay=replay, before_attempt=admit_attempt,
                                          limit=request.limit if isinstance(request, Run) else None)
            result = _summary(registry, key, attempts, replay=replay)
        with db:
            db.execute("""UPDATE actions SET experiment_id=?, result=?, result_hash=?
                          WHERE id=? AND result IS NULL""",
                       (key, result.model_dump_json(), digest(result.model_dump()), action))
            stored, checksum = db.execute("SELECT result, result_hash FROM actions WHERE id=?", (action,)).fetchone()
        return _verified(stored, checksum), False
