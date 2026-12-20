"""A local, predeclared trial family and its append-only history of attempts."""
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import pandas as pd

from .._reports import save_tables
from . import factors
from .archive import canonical, digest, revision, store_table, verify_table


_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, settings TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reliability_reports (
    experiment_id TEXT PRIMARY KEY REFERENCES experiments(id),
    manifest_sha256 TEXT NOT NULL, published_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trials (
    experiment_id TEXT NOT NULL REFERENCES experiments(id),
    number INTEGER NOT NULL, config_hash TEXT NOT NULL, config TEXT NOT NULL,
    PRIMARY KEY (experiment_id, number), UNIQUE (experiment_id, config_hash)
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    experiment_id TEXT NOT NULL, number INTEGER NOT NULL,
    started_at TEXT NOT NULL, finished_at TEXT, revision TEXT NOT NULL,
    mode TEXT NOT NULL CHECK(mode IN ('run','retry','replay')),
    reference_id INTEGER REFERENCES runs(id),
    status TEXT NOT NULL CHECK(status IN ('running','interrupted','succeeded','failed')),
    outcome TEXT, outcome_hash TEXT, matched INTEGER,
    FOREIGN KEY (experiment_id, number) REFERENCES trials(experiment_id, number)
);
CREATE INDEX IF NOT EXISTS by_experiment ON runs(experiment_id, id);
CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id),
    settings TEXT NOT NULL, numbers TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_runs (
    run_id INTEGER PRIMARY KEY REFERENCES runs(id), batch_id TEXT NOT NULL REFERENCES batches(id)
);
CREATE INDEX IF NOT EXISTS by_batch ON batch_runs(batch_id);
"""


def _now():
    return datetime.now(timezone.utc).isoformat()


class ExperimentBusy(RuntimeError):
    """Another worker owns the experiment lock."""


@contextmanager
def _exclusive(path):
    # The kernel releases this lock on exit, including after a killed worker.
    import fcntl
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ExperimentBusy("Experiment already running") from exc
        yield


def _results(history):
    """The first completed attempt is the permanent replay reference."""
    first, latest = {}, {}
    for run in history:
        if run["mode"] != "replay" and run["status"] in ("succeeded", "failed"):
            first.setdefault(run["number"], run)
            latest[run["number"]] = run
    return first, latest


class Registry:
    def __init__(self, root="outputs/experiments"):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.root / "registry.sqlite3", timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                yield db
        finally:
            db.close()

    def declare(self, panel, trials, *, protocol=None, **settings):
        """Commit the entire family in one transaction. Identical declarations share an ID."""
        spec, prefix = factors.prepare(panel, trials, **settings)
        if protocol is not None:
            if not isinstance(protocol, dict):
                raise ValueError("Expected a JSON analysis protocol")
            spec["protocol"] = json.loads(canonical(protocol))
        spec["revision"] = revision()
        spec["definitions_sha256"] = digest(spec["definitions"])
        spec["input_sha256"] = store_table(self.root / "inputs", prefix)
        key = digest(spec)
        configs = spec.pop("trials")
        with self._db() as db:
            added = db.execute("INSERT INTO experiments VALUES (?, ?, ?) ON CONFLICT(id) DO NOTHING",
                               (key, _now(), canonical(spec)))
            if added.rowcount:
                db.executemany("INSERT INTO trials VALUES (?, ?, ?, ?)",
                               [(key, i, digest(t), canonical(t)) for i, t in enumerate(configs, 1)])
        self.describe(key)
        return key

    def catalog(self):
        with self._db() as db:
            return [dict(id=r["id"], created_at=r["created_at"],
                         hypothesis=json.loads(r["settings"])["hypothesis"], trials=r["n"])
                    for r in db.execute("""
                        SELECT e.*, count(*) AS n FROM experiments e JOIN trials t
                        ON e.id=t.experiment_id GROUP BY e.id ORDER BY e.created_at""")]

    def describe(self, key):
        with self._db() as db:
            row = db.execute("SELECT settings FROM experiments WHERE id=?", (key,)).fetchone()
            if row is None:
                raise ValueError("Unknown experiment ID")
            spec = json.loads(row["settings"])
            spec["trials"] = []
            for trial in db.execute("SELECT * FROM trials WHERE experiment_id=? ORDER BY number", (key,)):
                config = json.loads(trial["config"])
                if trial["number"] != len(spec["trials"]) + 1 or digest(config) != trial["config_hash"]:
                    raise ValueError("Trial configuration checksum mismatch")
                spec["trials"].append(config)
        if digest(spec) != key:
            raise ValueError("Experiment declaration checksum mismatch")
        return spec

    def history(self, key):
        """Include failures, interrupted attempts and mismatching replays."""
        with self._db() as db:
            if not db.execute("SELECT 1 FROM experiments WHERE id=?", (key,)).fetchone():
                raise ValueError("Unknown experiment ID")
            rows = db.execute("SELECT * FROM runs WHERE experiment_id=? ORDER BY id", (key,))
            runs = [dict(row) for row in rows]
        for run in runs:
            run["revision"] = json.loads(run["revision"])
            if run["status"] in ("succeeded", "failed"):
                outcome = json.loads(run["outcome"])
                if digest(outcome) != run["outcome_hash"] or outcome["status"] != run["status"]:
                    raise ValueError("Run outcome checksum mismatch")
                run["outcome"] = outcome
                if run["matched"] is not None:
                    run["matched"] = bool(run["matched"])
        return runs

    def daily(self, key, run_id):
        """Read verified daily statistics for one successful attempt."""
        for run in self.history(key):
            if run["id"] == run_id and run["status"] == "succeeded":
                path = verify_table(self.root / "daily", run["outcome"]["daily_sha256"])
                return pd.read_parquet(path, engine="pyarrow")
        raise ValueError("Expected a successful run in this experiment")

    def inputs(self, key):
        """Verify implementation and restore the sealed train/validation prefix."""
        spec = self.describe(key)
        return spec, self._restore(spec, revision())

    def _restore(self, spec, current):
        for field in ("package_sha256", "versions"):
            if current[field] != spec["revision"][field]:
                raise ValueError(f"Experiment environment changed: {field}")
        path = verify_table(self.root / "inputs", spec["input_sha256"])
        return factors.restore(spec, pd.read_parquet(path, engine="pyarrow"))

    def run(self, key, *, limit=None, retry_failed=False):
        """Continue unfinished trials. Explicit retries never replace the original result."""
        return self._execute(key, limit=limit, retry_failed=retry_failed, replay=False)

    def replay(self, key):
        """Recompute all trials, including failures, and compare with the original outcomes."""
        return self._execute(key, limit=None, retry_failed=False, replay=True)

    def run_batch(self, key, batch_id, *, replay=False, limit=None, before_attempt=None):
        """Resume a bounded logical operation, returning all its completed attempts.

        The batch owns a fixed set of trial numbers. A guard may stop execution
        before the next attempt. Interrupted attempts remain in the history.
        """
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise ValueError("Expected a nonempty batch ID")
        if type(replay) is not bool or (replay and limit is not None):
            raise ValueError("Replay requires the full family")
        return self._execute(key, limit=limit, retry_failed=False, replay=replay,
                             batch_id=batch_id, before_attempt=before_attempt)

    def completed_batch(self, key, batch_id, *, replay=False, limit=None):
        """Only read a fully committed batch. Never start an attempt during reconciliation."""
        with self._db() as db:
            batch = db.execute("SELECT * FROM batches WHERE id=?", (batch_id,)).fetchone()
            if (not batch or batch["experiment_id"] != key
                    or batch["settings"] != canonical(dict(replay=replay, limit=limit))):
                raise ValueError("Missing or mismatched batch")
            ids = {row[0] for row in db.execute("SELECT run_id FROM batch_runs WHERE batch_id=?", (batch_id,))}
        numbers = json.loads(batch["numbers"])
        rows = [r for r in self.history(key) if r["id"] in ids]
        if (not numbers or [r["number"] for r in rows] != numbers or len(rows) != len(ids)
                or any(r["status"] not in ("succeeded", "failed") or (r["mode"] == "replay") != replay
                       for r in rows)):
            raise ValueError("Unresolved batch")
        for row in rows:
            if row["status"] == "succeeded":
                verify_table(self.root / "daily", row["outcome"]["daily_sha256"])
        return rows

    def _batch(self, key, batch_id, settings, numbers):
        with self._db() as db:
            db.execute("INSERT INTO batches VALUES (?, ?, ?, ?) ON CONFLICT(id) DO NOTHING",
                       (batch_id, key, canonical(settings), canonical(numbers)))
            batch = db.execute("SELECT * FROM batches WHERE id=?", (batch_id,)).fetchone()
            if batch["experiment_id"] != key or batch["settings"] != canonical(settings):
                raise ValueError("Batch ID already bound to different parameters")
            ids = {r[0] for r in db.execute("SELECT run_id FROM batch_runs WHERE batch_id=?", (batch_id,))}
            return json.loads(batch["numbers"]), ids

    def _execute(self, key, *, limit, retry_failed, replay, batch_id=None, before_attempt=None):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("Expected a positive trial limit")
        spec = self.describe(key)
        with _exclusive(self.root / f"{key}.lock"):
            with self._db() as db:
                db.execute("""UPDATE runs SET status='interrupted', finished_at=?
                              WHERE experiment_id=? AND status='running'""", (_now(), key))
            history = self.history(key)
            first, latest = _results(history)
            if replay and len(first) != len(spec["trials"]):
                raise ValueError("Complete the declared family before replay")
            current = revision()
            engine = self._restore(spec, current)
            if replay:
                for run in first.values():
                    if run["status"] == "succeeded":
                        verify_table(self.root / "daily", run["outcome"]["daily_sha256"])
            numbers = [i for i in range(1, len(spec["trials"]) + 1)
                       if replay or i not in latest or (retry_failed and latest[i]["status"] == "failed")]
            numbers = numbers[:limit]
            completed = {}
            if batch_id is not None:
                numbers, ids = self._batch(key, batch_id, dict(replay=replay, limit=limit), numbers)
                completed = {r["number"]: r["id"] for r in history
                             if r["id"] in ids and r["status"] in ("succeeded", "failed")}
            for i in numbers:
                if i in completed or (batch_id is not None and not replay and i in latest):
                    continue
                if before_attempt is not None:
                    before_attempt()
                config = spec["trials"][i - 1]
                mode = "replay" if replay else "retry" if i in first else "run"
                completed[i] = self._attempt(key, i, mode, current, first.get(i), engine, spec, config,
                                             batch_id=batch_id)
            selected = set(completed.values())
            return [run for run in self.history(key) if run["id"] in selected]

    def _attempt(self, key, number, mode, current, reference, engine, spec, config, *, batch_id):
        with self._db() as db:
            run_id = db.execute("""
                INSERT INTO runs(experiment_id, number, started_at, revision, mode, reference_id, status)
                VALUES (?, ?, ?, ?, ?, ?, 'running')""", (
                    key, number, _now(), canonical(current), mode, reference and reference["id"])).lastrowid
            if batch_id is not None:
                db.execute("INSERT INTO batch_runs VALUES (?, ?)", (run_id, batch_id))
        try:
            try:
                metrics, daily = factors.evaluate(engine, spec, factors.FactorTrial(**config))
            except factors.TrialFailure as exc:
                outcome = dict(status="failed", error=type(exc).__name__, reason=str(exc))
            except Exception as exc:
                # Do not persist arbitrary exception text, paths, tracebacks or environment variables.
                outcome = dict(status="failed", error=type(exc).__name__, message_sha256=digest(str(exc)))
            else:
                table = store_table(self.root / "daily", daily)
                outcome = dict(status="succeeded", metrics=metrics, daily_sha256=table)
            signature = digest(outcome)
            matched = None if reference is None else signature == reference["outcome_hash"]
            with self._db() as db:
                db.execute("""UPDATE runs SET finished_at=?, status=?, outcome=?, outcome_hash=?,
                              matched=? WHERE id=?""", (_now(), outcome["status"], canonical(outcome),
                                                       signature, matched, run_id))
        except BaseException:
            with self._db() as db:
                db.execute("""UPDATE runs SET finished_at=?, status='interrupted'
                              WHERE id=? AND status='running'""", (_now(), run_id))
            raise
        return run_id

    def comparison(self, key):
        """One row per declaration in original order, including unsuccessful candidates."""
        return self._comparison(self.describe(key), self.history(key))

    @staticmethod
    def _comparison(spec, history):
        first, latest = _results(history)
        grouped = defaultdict(list)
        for run in history:
            grouped[run["number"]].append(run)
        rows = []
        for number, config in enumerate(spec["trials"], 1):
            attempts = grouped[number]
            result = latest.get(number)
            row = dict(number=number, **config, config_hash=digest(config), attempts=len(attempts),
                       status=attempts[-1]["status"] if attempts else "pending")
            if result:
                outcome = result["outcome"]
                row.update(status=result["status"], run_id=result["id"], original_id=first[number]["id"],
                           error=outcome.get("reason", outcome.get("error")))
                for block, metrics in outcome.get("metrics", {}).items():
                    row.update({f"{block}_{k}": v for k, v in metrics.items()})
            replays = [r for r in attempts if r["mode"] == "replay"]
            row["replay_match"] = replays[-1]["matched"] if replays else None
            rows.append(row)
        return pd.DataFrame(rows).set_index("number")

    def export(self, key):
        """Write a fresh, offline audit report without rerunning any trial."""
        summary = dict(experiment_id=key, declaration=self.describe(key), runs=self.history(key))
        comparison = self._comparison(summary["declaration"], summary["runs"])
        return save_tables(self.root / "reports", summary, {"comparison": comparison})
