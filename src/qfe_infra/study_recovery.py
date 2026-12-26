"""Resume a fixed series of local research calculations and citation writes.

Charge before calculating. Save the precise output before writing a citation.
A process may die between these two SQLite commits. Reconcile the *same*
reference on restart without recomputing or changing the receipt time.
"""
from base64 import b64decode, b64encode
from time import time
from uuid import uuid4

from pydantic import ConfigDict, Field, model_validator

from .evidence_memory import EvidenceMemory, Instant, Record, reference
from .experiments.archive import digest, revision
from .lab.contract import Digest, Positive, Strict, Token
from .mission_clock import start_timer
from .mission_store import MissionStore
from .wake import stop_reason


class Plan(Strict):
    """The host binds project code, data and hypotheses through specification_sha256."""
    model_config = ConfigDict(revalidate_instances="always")

    steps: tuple[Token, ...] = Field(min_length=1, max_length=256)
    specification_sha256: Digest
    attempts: Positive
    seconds: float = Field(gt=0)
    expires_at: Instant | None = None
    repeatable: bool = False

    @model_validator(mode="after")
    def distinct(self):
        if len(self.steps) != len(set(self.steps)):
            raise ValueError("A source id must identify one step")
        return self


def _binding(plan, permissions):
    if tuple(permissions) != ("research",):
        raise PermissionError("Requires a research-only grant")
    plan = Plan.model_validate(plan)
    code = revision()
    identity = digest([plan.model_dump(mode="json"), code["package_sha256"], code["versions"]])
    return plan, identity


def create(root, plan, *, permissions):
    """Allocate a private mission. Existing directories are never recycled."""
    plan, identity = _binding(plan, permissions)
    mission_id = "m_" + uuid4().hex
    store = MissionStore(root, mission_id, create=True)
    EvidenceMemory(store.path / "evidence.sqlite3")
    summary = dict(kind="study.v1", mission_id=mission_id, identity=identity,
                   status="running", steps=0, attempts=0, receipts={},
                   budget=dict(attempts=plan.attempts, seconds=plan.seconds),
                   expires_at=plan.expires_at.timestamp() if plan.expires_at else None)
    store.save(dict(summary=summary, start=time(), timer=start_timer(), phase="ready"), "created")
    return mission_id


def _prepare(store, state, step, calculate):
    summary = state["summary"]
    summary["attempts"] += 1
    state["phase"] = "calculating"
    store.save(state, "intent", source=step, attempt=summary["attempts"])
    reason = stop_reason(state, store.cancelled(), time())
    if reason:
        return reason

    row, payload = calculate(store.mission_id, step)
    row = Record.model_validate(row)
    if (row.mission_id != store.mission_id or row.source_id != step or row.revision != 1
            or row.finding == "withdrawn" or row.received_at.timestamp() > time()):
        raise ValueError("Expected a current study's initial, already received citation")
    if type(payload) is not bytes or not 0 < len(payload) <= 1_048_576:
        raise ValueError("Store a nonempty summary up to 1 MiB")
    ref = reference(row, source=payload)
    state.update(phase="prepared", pending=dict(ref=ref, record=row.model_dump_json(),
                                                source=b64encode(payload).decode("ascii")))
    store.save(state, "prepared", source=step, ref=ref)
    return None


def _publish(store, state, memory):
    pending = state["pending"]
    ref = pending["ref"]
    row = Record.model_validate_json(pending["record"])
    recovered = memory.confirmed(ref)
    if not recovered:
        source = b64decode(pending["source"], validate=True)
        if reference(row, source=source) != ref:
            raise ValueError("Pending citation mismatch")
        # Cancellation and local publication have a definite order. Never
        # checkpoint inside the guard, which holds the mission write lock.
        try:
            with store.effect_guard():
                reason = stop_reason(state, False, time())
                if reason:
                    return reason
                if memory.record(row, source=source) != ref:
                    raise ValueError("Unexpected citation identity")
        except PermissionError:
            if store.cancelled():
                return "cancelled"
            raise
    summary = state["summary"]
    summary["receipts"][row.source_id] = ref
    summary["steps"] += 1
    del state["pending"]
    state["phase"] = "ready"
    store.save(state, "receipt", ref=ref, recovered=recovered)
    return None


def resume(root, mission_id, plan, calculate, *, permissions, max_steps=None):
    """Run up to max_steps new steps, or all if omitted.

    The trusted host callback calculate(mission_id, step) returns a Record
    and compact source bytes. Opt in to retries only for pure computations.
    An interrupted callback otherwise stops for independent reconciliation.
    """
    plan, identity = _binding(plan, permissions)
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("Expected positive step limit")
    store = MissionStore(root, mission_id)
    with store.writer():
        state = store.load()
        summary = state["summary"]
        if summary.get("kind") != "study.v1" or summary["identity"] != identity:
            raise PermissionError("Study specification, budget or environment changed")
        path = store.path / "evidence.sqlite3"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing evidence archive")
        memory = EvidenceMemory(path)
        if not all(memory.confirmed(ref) for ref in summary["receipts"].values()):
            raise ValueError("Missing citation")
        if summary["status"] != "running":
            store.export(summary)
            return summary

        initial = summary["steps"]
        while True:
            if state["phase"] == "prepared":
                # Reconcile any existing effect even after expiry. A fresh
                # citation would require a still-valid grant inside the guard.
                reason = _publish(store, state, memory)
                if reason:
                    break
            if state["phase"] == "calculating" and not plan.repeatable:
                reason = "unknown_effect"
                break
            reason = stop_reason(state, store.cancelled(), time())
            if reason:
                break
            if summary["steps"] == len(plan.steps):
                reason = "completed"
                break
            if summary["attempts"] >= plan.attempts:
                reason = "budget_exhausted"
                break
            if max_steps is not None and summary["steps"] - initial == max_steps:
                return summary
            reason = _prepare(store, state, plan.steps[summary["steps"]], calculate)
            if reason:
                break

        summary["status"] = reason
        store.save(state, "terminal", status=reason)
        store.export(summary)
        return summary
