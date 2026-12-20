"""Local mission checkpoints, committed atomically with their audit events."""
from contextlib import closing, contextmanager
import json
from pathlib import Path
import re
import sqlite3
from time import time
from uuid import uuid4

from .mission_clock import elapsed
from .experiments.archive import canonical, digest
from .experiments.registry import _exclusive


class MissionStore:
    """Private host directory. One writer per mission, concurrent inspection and cancellation."""

    def __init__(self, root, mission_id, *, create=False):
        if not isinstance(mission_id, str) or not re.fullmatch("m_[0-9a-f]{32}", mission_id):
            raise ValueError("Invalid mission ID")
        self.mission_id = mission_id
        self.path = Path(root) / mission_id[2:]
        self.database = self.path / "mission.sqlite3"
        if create:
            self.path.mkdir(parents=True, mode=0o700)
            with closing(sqlite3.connect(self.database)) as db:
                db.executescript("""
                    CREATE TABLE log(seq INTEGER PRIMARY KEY, event TEXT NOT NULL,
                                     state_hash TEXT NOT NULL, checksum TEXT NOT NULL);
                    CREATE TABLE checkpoint(id INTEGER PRIMARY KEY CHECK(id=1), seq INTEGER, state TEXT);
                    CREATE TABLE control(cancel INTEGER NOT NULL);
                    INSERT INTO control VALUES(0);
                """)
        if self.path.is_symlink() or self.database.is_symlink() or not self.database.is_file():
            raise ValueError("Unknown mission")

    def writer(self):
        return _exclusive(self.path / "worker.lock")

    def load(self, *, events=None):
        """Optionally collect the integrity-checked trace from the same read transaction."""
        with closing(sqlite3.connect(self.database)) as db:
            db.execute("BEGIN")
            row = db.execute("SELECT seq,state FROM checkpoint").fetchone()
            checksum = ""
            seq = 0
            for n, event, fingerprint, link in db.execute("SELECT * FROM log ORDER BY seq"):
                checksum = digest([checksum, n, event, fingerprint])
                if seq+1 != n or checksum != link:
                    raise ValueError("Invalid event chain")
                if events is not None:
                    events.append(json.loads(event))
                seq = n
            if not row or not seq or row[0] != seq or fingerprint != digest(row[1]):
                raise ValueError("Invalid checkpoint")
            state = json.loads(row[1])
            if state["summary"]["mission_id"] != self.mission_id:
                raise ValueError("Wrong mission")
            return state

    def load_qah(self, *, allow_allocation=False):
        """Only synthetic allocation shares the research status and cancel controls."""
        state = self.load()
        summary = state["summary"]
        if (allow_allocation and summary.get("kind") == "allocation.v1"
                and summary.get("permissions") == ["simulation"] and "decisions" in state):
            return state
        # Early QAH checkpoints had no kind. An explicit null or other kind is never legacy.
        if (summary.get("kind", "qah.v1") != "qah.v1" or summary.get("run_id") != self.mission_id[2:]
                or type(state.get("read_only")) is not bool or "journal_hash" not in state):
            raise PermissionError("Expected a QAH research mission")
        return state

    def cancelled(self):
        with closing(sqlite3.connect(self.database)) as db:
            return bool(db.execute("SELECT cancel FROM control").fetchone()[0])

    @contextmanager
    def effect_guard(self):
        """Serialize one local effect with cancel(). Its receipt still needs reconciliation."""
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT cancel FROM control").fetchone()[0]:
                raise PermissionError("Cancelled before submission")
            yield

    def cancel(self):
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            state, = db.execute("SELECT state FROM checkpoint").fetchone()
            if json.loads(state)["summary"]["status"] == "running":
                db.execute("UPDATE control SET cancel=1")

    def save(self, checkpoint, kind, **fields):
        state = checkpoint
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if kind == "terminal" and db.execute("SELECT cancel FROM control").fetchone()[0]:
                if state["summary"]["status"] == "completed":
                    state["summary"]["status"] = fields["status"] = "cancelled"
            tail = db.execute("SELECT seq,checksum FROM log ORDER BY seq DESC LIMIT 1").fetchone()
            n, previous = tail or (0, "")
            event = canonical(dict(kind=kind, step=state["summary"]["steps"],
                                   elapsed=max(0., elapsed(state, time())), **fields))
            text = canonical(state)
            fingerprint = digest(text)
            db.execute("INSERT INTO log VALUES(?,?,?,?)",
                       (n+1, event, fingerprint, digest([previous, n+1, event, fingerprint])))
            db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?,?)", (n+1, text))

    def export(self, summary):
        """Derived views only. Recreate on terminal reconnect if a write was interrupted."""
        with closing(sqlite3.connect(self.database)) as db:
            trace = "".join(row[0]+"\n" for row in db.execute("SELECT event FROM log ORDER BY seq"))
        for name, content in [("trace.jsonl", trace), ("summary.json", json.dumps(summary, indent=2))]:
            temp = self.path / (".export-" + uuid4().hex)
            temp.write_text(content, encoding="utf8")
            temp.replace(self.path / name)
