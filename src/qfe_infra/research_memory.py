"""Bounded, mission-local evidence views for the synthetic factor task."""
from contextlib import closing
from datetime import datetime, timezone
import sqlite3
from typing import Literal

from pydantic import AwareDatetime, model_validator

from .lab.contract import Positive, Strict, Token


Mode = Literal["fixed", "retrieve", "compact", "combined"]
Topic = Literal["REV_5", "MOM_20", "MOM_252_21"]
CUTOFF = datetime(2021, 12, 3, 23, 59, 59, tzinfo=timezone.utc)


class Evidence(Strict):
    """A host-classified observation, never a document or an instruction."""
    mission_id: Token
    source_id: Token
    revision: Positive
    observed_at: AwareDatetime
    published_at: AwareDatetime
    available_at: AwareDatetime
    received_at: AwareDatetime
    topic: Topic
    horizon: Literal[1, 5]
    finding: Literal["computed", "short_history", "contradiction", "matched", "withdrawn"]

    @model_validator(mode="after")
    def chronology(self):
        if self.observed_at > self.published_at or self.received_at < max(self.published_at, self.available_at):
            raise ValueError("Invalid evidence chronology")
        return self

    @property
    def ref(self):
        return f"{self.source_id}@{self.revision}"

    @property
    def adverse(self):
        return self.finding in ("short_history", "contradiction")


class ContextLimit(ValueError):
    pass


class ResearchMemory:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS evidence (
                mission TEXT, source TEXT, revision INTEGER, fact TEXT NOT NULL,
                PRIMARY KEY(mission,source,revision))""")

    def record(self, items):
        """Identical ingestion is idempotent. Corrections require higher source revisions."""
        with closing(sqlite3.connect(self.path)) as db, db:
            for item in items:
                row = Evidence.model_validate(item)
                key = row.mission_id, row.source_id, row.revision
                db.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?)", (*key, row.model_dump_json()))
                stored, = db.execute("SELECT fact FROM evidence WHERE mission=? AND source=? AND revision=?",
                                     key).fetchone()
                if Evidence.model_validate_json(stored) != row:
                    raise ValueError("Conflicting evidence revision")

    def visible(self, mission_id, *, cutoff, as_of):
        """Market cutoff gates source information, mission time gates local learning."""
        if cutoff.utcoffset() is None or as_of.utcoffset() is None:
            raise ValueError("Expected aware cutoffs")
        latest = {}
        with closing(sqlite3.connect(self.path)) as db:
            for source, revision, data in db.execute(
                    "SELECT source,revision,fact FROM evidence WHERE mission=? ORDER BY revision", (mission_id,)):
                row = Evidence.model_validate_json(data)
                if (mission_id, source, revision) != (row.mission_id, row.source_id, row.revision):
                    raise ValueError("Evidence identity mismatch")
                if max(row.published_at, row.available_at) <= min(cutoff, as_of) and row.received_at <= as_of:
                    latest[source] = row
        return [r for r in latest.values() if r.finding != "withdrawn"]

    def assemble(self, mission_id, *, cutoff, as_of, topic, mode, byte_limit, base):
        """Return the actual observation. Charge the serialized header and every reference."""
        if mode not in ("fixed", "retrieve", "compact", "combined"):
            raise ValueError("Unknown memory mode")
        base = base.model_copy(update={"data_cutoff": cutoff.isoformat(), "knowledge_at": as_of.isoformat()})
        facts = self.visible(mission_id, cutoff=cutoff, as_of=as_of)
        retrieve = mode in ("retrieve", "combined")
        compact = mode in ("compact", "combined")
        facts.sort(key=lambda r: (r.adverse, retrieve and r.topic == topic, r.received_at, r.ref), reverse=True)
        groups = {}

        def render():
            lines = tuple(" ".join((label, *refs)) for label, refs in groups.values())
            return base.model_copy(update=dict(evidence=lines))

        result = render()
        if len(result.model_dump_json().encode()) > byte_limit:
            raise ContextLimit("Task constraints exceed the context budget")
        for row in facts:
            label = f"{row.topic}/{row.horizon}/{row.finding}"
            key = label if compact else row.ref
            if key not in groups:
                groups[key] = (label, [])
            refs = groups[key][1]
            refs.append(row.ref)
            candidate = render()
            if len(candidate.model_dump_json().encode()) > byte_limit:
                refs.pop()
                if not refs:
                    del groups[key]
                if row.adverse:
                    raise ContextLimit("Cannot retain counterevidence")
                if not retrieve:
                    break
            else:
                result = candidate
        return result


def remember_attempts(memory, mission_id, result, received_at):
    """Reference only verified attempts, retaining run failures even when replay matches."""
    records = []
    for attempt in result.attempts:
        trial = result.trials[attempt.number-1]
        if attempt.mode == "replay":
            finding = "matched" if attempt.matched else "contradiction"
        elif attempt.status == "succeeded":
            finding = "computed"
        else:
            finding = "short_history" if (attempt.reason or "").startswith("Insufficient ") else "contradiction"
        records.append(Evidence(mission_id=mission_id, source_id=f"attempt{attempt.id}", revision=1,
                                observed_at=CUTOFF, published_at=CUTOFF, available_at=CUTOFF,
                                received_at=received_at, topic=trial.factor, horizon=trial.horizon,
                                finding=finding))
    memory.record(records)
