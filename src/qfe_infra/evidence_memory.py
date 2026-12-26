"""Host-authorized, dated research citations. Only Context crosses the model boundary."""
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
from typing import Annotated, Literal

from pydantic import AfterValidator, AwareDatetime, BeforeValidator, ConfigDict, Field, model_validator

from .experiments.archive import digest
from .lab.contract import Digest, Positive, Strict, Token
from .research_memory import ContextLimit


def _exact_time(value, info):
    # Validate precision before Pydantic can truncate a date or infer epoch units.
    if isinstance(value, datetime) and not getattr(value, "nanosecond", 0):
        return value
    if info.mode == "json" and type(value) is str and re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
            r"(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-5][0-9])", value):
        return datetime.fromisoformat(value)
    raise ValueError("Expected an aware instant with at most microsecond precision")


Instant = Annotated[AwareDatetime, BeforeValidator(_exact_time),
                    AfterValidator(lambda t: t.astimezone(timezone.utc))]


class _Message(Strict):
    model_config = ConfigDict(revalidate_instances="always")


class _Fact(_Message):
    revision: int = Field(default=1, ge=1, lt=2**63)
    kind: Literal["research", "statistics", "literature"]
    finding: Literal["support", "contradiction", "inconclusive", "withdrawn"]
    observed_at: Instant
    published_at: Instant
    available_at: Instant
    received_at: Instant

    @model_validator(mode="after")
    def chronology(self):
        if self.observed_at > self.published_at or self.received_at < max(self.published_at, self.available_at):
            raise ValueError("Invalid evidence chronology")
        return self


class Record(_Fact):
    """One host-classified source. A topic identifies one precise proposition."""
    mission_id: Token
    source_id: Token
    topic: Token


class Grant(_Message):
    """The host binds a reader to an exact set of publishers, topics, clocks and budget."""
    reader: Token
    sources: tuple[Token, ...]
    topics: tuple[Token, ...]
    cutoff: Instant
    as_of: Instant
    byte_limit: Positive = 4096

    def scope(self, topic):
        policy = self.model_dump(mode="json")
        policy.update(sources=sorted(set(self.sources)), topics=sorted(set(self.topics)))
        return digest([policy, topic])


class Citation(_Fact):
    ref: Digest


class Context(_Message):
    scope: Digest
    cutoff: Instant
    as_of: Instant
    conflict: bool
    omitted: int = Field(ge=0)
    items: tuple[Citation, ...]


def reference(record: Record, *, source: bytes) -> str:
    """Content commitment reproducible from the publisher's independent archive."""
    row = Record.model_validate(record)
    if type(source) is not bytes or not source:
        raise ValueError("Expected nonempty source bytes")
    return _commitment(row, sha256(source).hexdigest())


def _commitment(row, source_sha256):
    return digest(dict(version="evidence.v1", record=row.model_dump(mode="json"),
                       source_sha256=source_sha256))


class EvidenceMemory:
    """Private SQLite archive. Neither this writer nor the reader factory is a model tool."""
    def __init__(self, path):
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS citations (
                mission TEXT NOT NULL, source TEXT NOT NULL, revision INTEGER NOT NULL,
                topic TEXT NOT NULL, metadata TEXT NOT NULL, payload BLOB NOT NULL,
                source_sha256 TEXT NOT NULL, ref TEXT NOT NULL UNIQUE, PRIMARY KEY (mission,source,revision))""")

    def record(self, record: Record, *, source: bytes) -> str:
        row = Record.model_validate(record)
        ref = reference(row, source=source)
        key = row.mission_id, row.source_id
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("""SELECT topic,metadata,payload,source_sha256,ref FROM citations
                WHERE mission=? AND source=? AND revision=?""", (*key, row.revision)).fetchone()
            if current:
                if current != (row.topic, row.model_dump_json(), source, sha256(source).hexdigest(), ref):
                    raise ValueError("Conflicting evidence revision")
                return ref
            prior = db.execute("""SELECT metadata,source_sha256,ref FROM citations WHERE mission=? AND source=?
                ORDER BY revision DESC LIMIT 1""", key).fetchone()
            if prior:
                old = Record.model_validate_json(prior[0])
                if _commitment(old, prior[1]) != prior[2]:
                    raise ValueError("Evidence checksum mismatch")
                if (old.finding == "withdrawn" or row.revision != old.revision+1
                        or row.topic != old.topic or row.kind != old.kind
                        or row.published_at < old.published_at or row.available_at < old.available_at
                        or row.received_at < old.received_at):
                    raise ValueError("Invalid evidence revision")
            elif row.revision != 1 or row.finding == "withdrawn":
                raise ValueError("Expected an initial observation")
            db.execute("INSERT INTO citations VALUES (?,?,?,?,?,?,?,?)",
                       (*key, row.revision, row.topic, row.model_dump_json(), source,
                        sha256(source).hexdigest(), ref))
        return ref

    def confirmed(self, ref: str) -> bool:
        """Check one host receipt by content without publishing or revealing a source."""
        if type(ref) is not str or not re.fullmatch("[a-f0-9]{64}", ref):
            raise ValueError("Invalid citation reference")
        with closing(sqlite3.connect(self.path)) as db:
            item = db.execute("""SELECT mission,source,revision,topic,metadata,payload,source_sha256
                                  FROM citations WHERE ref=?""", (ref,)).fetchone()
        if item is None:
            return False
        mission, source, revision, topic, metadata, payload, checksum = item
        row = Record.model_validate_json(metadata)
        if ((row.mission_id, row.source_id, row.revision, row.topic) != (mission, source, revision, topic)
                or sha256(payload).hexdigest() != checksum or reference(row, source=payload) != ref):
            raise ValueError("Evidence receipt mismatch")
        return True

    def reader(self, grant: Grant) -> "Reader":
        return Reader(self.path, Grant.model_validate(grant))


def _latest(db, grant, topic):
    """One consistent SQLite snapshot. Gate versions before selecting the latest one."""
    if type(topic) is not str or topic not in grant.topics:
        raise PermissionError("Topic not granted")
    latest = {}
    for mission in sorted(set(grant.sources)):
        history = db.execute("""SELECT source,revision,topic,metadata,source_sha256,ref
                FROM citations WHERE mission=? AND source IN (
                    SELECT source FROM citations WHERE mission=? AND topic=?)
                ORDER BY source,revision""", (mission, mission, topic))
        revisions = {}
        for source, revision, label, text, fingerprint, ref in history:
            row = Record.model_validate_json(text)
            if ((row.mission_id, row.source_id, row.revision, row.topic) != (mission, source, revision, topic)
                    or label != topic or revision != revisions.get(source, 0)+1):
                raise ValueError("Evidence identity mismatch")
            revisions[source] = revision
            # Authenticate the clock before filtering. A corrupt withdrawal timestamp
            # must not revive an older result. No future source bytes are read.
            if _commitment(row, fingerprint) != ref:
                raise ValueError("Evidence checksum mismatch")
            if max(row.published_at, row.available_at) <= grant.cutoff and row.received_at <= grant.as_of:
                latest[mission, source] = row, ref
    for row, ref in latest.values():
        payload, = db.execute("SELECT payload FROM citations WHERE ref=?", (ref,)).fetchone()
        if reference(row, source=payload) != ref:
            raise ValueError("Evidence checksum mismatch")
        if row.finding != "withdrawn":
            yield row, ref, payload


def _project(row, ref):
    return Citation(ref=ref, **row.model_dump(include=set(_Fact.model_fields)))


@dataclass(frozen=True)
class Reader:
    """A trusted adapter passes only recall's result to an untrusted consumer."""
    path: Path
    grant: Grant

    def recall(self, topic: str) -> Context:
        g = self.grant
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("BEGIN")
            facts = [_project(row, ref) for row, ref, _ in _latest(db, g, topic)]
        priority = {"contradiction": 2, "inconclusive": 1, "support": 0}
        facts.sort(key=lambda item: (priority[item.finding], item.received_at, item.ref), reverse=True)
        kinds = {f.finding for f in facts}
        required = sum(f.finding != "support" for f in facts) + int("support" in kinds)
        context = Context(scope=g.scope(topic), cutoff=g.cutoff, as_of=g.as_of,
                          conflict={"support", "contradiction"} <= kinds, omitted=len(facts), items=())
        # Empty JSON array already includes both brackets. Charge separators and the
        # changing number of omitted items, even at decimal digit boundaries.
        size = len(context.model_dump_json().encode())
        if size > g.byte_limit:
            raise ContextLimit("Evidence header exceeds budget")
        count = 0
        for fact in facts:
            remaining = len(facts)-count
            size += (len(fact.model_dump_json().encode()) + bool(count)
                     + len(str(remaining-1)) - len(str(remaining)))
            if size > g.byte_limit:
                break
            count += 1
        if count < required:
            raise ContextLimit("Cannot preserve adverse evidence and each side")
        return context.model_copy(update=dict(items=tuple(facts[:count]), omitted=len(facts)-count))

    def resolve(self, ref: str) -> tuple[Record, bytes]:
        """Host-only source recovery. A digest alone grants no access."""
        if type(ref) is str:
            with closing(sqlite3.connect(self.path)) as db:
                db.execute("BEGIN")
                item = db.execute("SELECT mission,topic FROM citations WHERE ref=?", (ref,)).fetchone()
                if item and item[0] in self.grant.sources and item[1] in self.grant.topics:
                    for row, key, payload in _latest(db, self.grant, item[1]):
                        if key == ref:
                            return row, payload
        raise ValueError("Citation not visible")

    def verify(self, ref: str, *, source: bytes) -> Record:
        row, _ = self.resolve(ref)
        if reference(row, source=source) != ref:
            raise ValueError("Source mismatch")
        return row


def reliability_source(db, key, *, expected_sha256):
    """Recheck the pinned Phase 25 archive. Classify a threshold crossing only."""
    from .experiments.archive import canonical
    from .experiments.reliability import verify_frozen

    if type(expected_sha256) is not str or len(expected_sha256) != 64:
        raise ValueError("Independent reliability digest required")
    report = verify_frozen(db, key, expected_sha256=expected_sha256)
    protocol = report["declaration"]["protocol"]
    diagnostics = report["diagnostics"]
    crossed = diagnostics["dsr"] >= 1-protocol["plan"]["alpha"]
    if (protocol["kind"] != "validation_reliability_v1" or report["holdout"] != "sealed"
            or crossed != diagnostics["flags"]["dsr"] or diagnostics["trials"] != protocol["trials"]):
        raise ValueError("Inconsistent validation evidence")
    # The archived sample date cannot backdate knowledge of a later analysis.
    published = datetime.fromisoformat(report["published_at"])
    row = Record(mission_id=key, source_id=expected_sha256, kind="statistics",
                 topic="validation_dsr_at_least_one_minus_alpha",
                 finding="support" if crossed else "contradiction",
                 observed_at=datetime.fromisoformat(report["known_through"]).replace(tzinfo=timezone.utc),
                 published_at=published, available_at=published, received_at=published)
    return row, canonical(report).encode()


def research_sources(root, mission_id):
    """Reconstruct validation feasibility from a completed QAH research mission."""
    from .experiments.archive import canonical
    from .lab import synthetic_tools
    from .mission_store import MissionStore
    from .research_memory import CUTOFF
    from .research_mission import audit

    store = MissionStore(root, mission_id)
    state = store.load_qah()
    summary = state["summary"]
    if state["phase"] != "terminal" or summary["status"] != "completed" or "analysis" not in summary:
        raise ValueError("Expected a completed research mission")
    tools = synthetic_tools(store.path / "lab", caller_id="qah", read_only=True)
    analysis = audit(tools, summary)
    if (analysis != summary["analysis"] or analysis["decision"] != summary["conclusion"]
            or digest(tools.events()) != state["journal_hash"] or analysis["holdout"] != "sealed"):
        raise ValueError("Research evidence mismatch")
    received = datetime.fromisoformat(state["received_at"])
    rows = []
    for item in analysis["family"]:
        source = canonical(dict(mission_id=mission_id, experiment_id=summary["experiment_id"],
                                input_sha256=summary["input_sha256"], plan_sha256=analysis["plan_sha256"],
                                **{k: item[k] for k in ("candidate", "reference", "replay",
                                                       "outcome", "reason", "days")})).encode()
        finding = "inconclusive"
        if item["days"]:
            finding = "support"
        elif (item["reason"] or "").startswith("Insufficient "):
            finding = "contradiction"
        record = Record(mission_id=mission_id, source_id=f"trial_{item['reference']}",
                        topic="computable_"+item["candidate"].replace("/", "_"), kind="research",
                        finding=finding, observed_at=CUTOFF, published_at=CUTOFF,
                        available_at=CUTOFF, received_at=received)
        rows.append((record, source))
    return tuple(rows)


def grade(context: Context, *, grant: Grant, topic: str, expected, forbidden=()):
    """Compare to independently selected (Record, bytes) pairs, counting each target once."""
    context = Context.model_validate(context)
    grant = Grant.model_validate(grant)
    targets, denied = {}, set()
    for row, source in expected:
        if row.topic != topic or row.finding == "withdrawn":
            raise ValueError("Invalid grading target")
        ref = reference(row, source=source)
        targets[ref] = _project(row, ref)
        if (topic not in grant.topics or row.mission_id not in grant.sources
                or max(row.published_at, row.available_at) > grant.cutoff
                or row.received_at > grant.as_of):
            denied.add(ref)
    forbidden = set(forbidden)
    if targets.keys() & forbidden:
        raise ValueError("Contradictory grading labels")
    findings = {f.finding for f in targets.values()}
    adverse = {ref for ref, f in targets.items() if f.finding == "contradiction"}
    conflict = {"support", "contradiction"} <= findings
    cited = [item.ref for item in context.items]
    faithful = {item.ref for item in context.items if item == targets.get(item.ref)} - denied
    leaks = sum(ref in forbidden or ref in denied for ref in cited)
    size = len(context.model_dump_json().encode())
    scoped = (topic in grant.topics and context.scope == grant.scope(topic)
              and context.as_of == grant.as_of and context.cutoff == grant.cutoff and size <= grant.byte_limit)
    return dict(bytes=size, cited=len(cited), expected=len(targets), faithful=len(faithful),
                adverse=len(adverse), adverse_cited=len(adverse & faithful), leaks=leaks,
                conflict_expected=conflict, conflict_reported=context.conflict, scoped=scoped,
                exact=scoped and conflict == context.conflict and context.omitted == 0
                and len(cited) == len(faithful) == len(targets))
