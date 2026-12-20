"""LLM19. Checkpointed, local issuer research under an explicit research-only grant."""
from time import time
from uuid import uuid4

from .corporate.research import Evidence, menu, propose, review
from .experiments.archive import digest, revision
from .mission_clock import start_timer
from .mission_store import MissionStore
from .qah import Budget, Decision, _identity, _run_menu

LIMITS = Budget(calls=4, attempts=4, steps=4, tokens=1024, context_bytes=768, seconds=60.)
GRANT = ("issuer_research",)


class IssuerScript:
    """Predeclared policy for the PLANT filing IDs and steady-state exercise."""

    configuration_sha256 = digest("plant-steady-state-v1")

    def choose(self, prompt, letters, tokens_left):
        for action in ("Q1-A", "Q1", "replace_depreciation", "FCFF", "higher_unit_cost"):
            if action in letters.values():
                return Decision(action=action, tokens=0)
        raise ValueError("Unknown issuer question")


def create(root, packet, model, *, permissions, budget=LIMITS, expires_at=None):
    if tuple(permissions) != GRANT:
        raise PermissionError("Require only the issuer research grant")
    budget = Budget.model_validate(budget)
    if expires_at is not None and (type(expires_at) not in (int, float) or not 0 < expires_at < float("inf")):
        raise ValueError("Invalid expiry")
    if type(packet) is not Evidence:
        raise ValueError("Expected issuer evidence")
    evidence = packet.record()
    identity = _identity(model)
    code = revision()
    mission_id = "m_" + uuid4().hex
    store = MissionStore(root, mission_id, create=True)
    summary = dict(kind="issuer.v1", status="running", mission_id=mission_id, permissions=list(GRANT),
                   budget=budget.model_dump(), expires_at=expires_at, steps=0, calls=0, attempts=0, tokens=0,
                   as_of=packet.cutoff, evidence_sha256=digest(evidence), code=code, identity=identity,
                   actions=[], errors=[])
    state = dict(summary=summary, evidence=evidence, start=time(), timer=start_timer(), phase="ready")
    store.save(state, "created", evidence_sha256=summary["evidence_sha256"])
    return mission_id


def resume(root, mission_id, packet, model, *, max_steps=4):
    """Resume confirmed choices once. Never retry an inference with unknown usage."""
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError("Expected a nonnegative step limit")
    store = MissionStore(root, mission_id)
    with store.writer():
        state = store.load()
        s = state["summary"]
        if (type(packet) is not Evidence or s.get("kind") != "issuer.v1" or s["permissions"] != list(GRANT)
                or s["identity"] != _identity(model) or s["evidence_sha256"] != digest(packet.record())
                or s["code"]["package_sha256"] != revision()["package_sha256"]):
            raise PermissionError("Issuer mission binding changed")

        def grade(actions):
            proposal = propose(packet, actions)
            return proposal, review(packet, proposal)

        return _run_menu(store, state, model, count=4, max_steps=max_steps, grade=grade,
                         question=lambda actions: menu(packet, actions),
                         fingerprint=lambda: digest(packet.record()))


def approved(root, mission_id):
    """Expose a report only after the durable terminal decision, including cancellation checks."""
    s = MissionStore(root, mission_id).load()
    if s["summary"].get("kind") != "issuer.v1" or s["summary"]["status"] != "completed":
        raise PermissionError("No approved issuer report")
    return s["approved"]
