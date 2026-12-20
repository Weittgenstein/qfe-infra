"""Host-owned event admission for durable QAH missions. No model or tool runs here."""
from datetime import datetime, timezone
from time import time

from pydantic import AwareDatetime, ConfigDict, Field, field_validator, model_validator

from .experiments.archive import digest
from .lab.contract import Digest, Positive, Strict, Token
from .mission_clock import elapsed
from .mission_store import MissionStore
from .research_memory import CUTOFF


class Subscription(Strict):
    model_config = ConfigDict(revalidate_instances="always")
    source: Token
    topic: Token
    max_age_seconds: Positive
    max_wakes: int = Field(gt=0, le=256)
    steps_per_wake: Positive


class Release(Strict):
    model_config = ConfigDict(revalidate_instances="always")
    source: Token
    topic: Token
    observed_at: AwareDatetime
    published_at: AwareDatetime
    available_at: AwareDatetime
    received_at: AwareDatetime
    revision: Positive
    content_sha256: Digest

    @field_validator("observed_at", "published_at", "available_at", "received_at")
    @classmethod
    def utc(cls, stamp):
        return stamp.astimezone(timezone.utc)

    @model_validator(mode="after")
    def valid_times(self):
        if self.observed_at > self.published_at or self.received_at < self.known:
            raise ValueError("Invalid release chronology")
        return self

    @property
    def known(self):
        return max(self.published_at, self.available_at)


def budget_status(state, cancelled, now):
    """Check both absolute expiry and the duration since the original start."""
    spent = elapsed(state, now)
    s = state["summary"]
    if cancelled:
        return "cancelled", spent
    if "timer_stop" in state:
        return state["timer_stop"], spent
    if s["expires_at"] is not None and max(now, state["start"]+spent) >= s["expires_at"]:
        return "expired", spent
    if not 0 <= spent < s["budget"]["seconds"]:
        return "budget_exhausted", spent
    return None, spent


def stop_reason(state, cancelled, now):
    return budget_status(state, cancelled, now)[0]


def _classify(state, event, clock):
    summary = state["summary"]
    rule = Subscription(**summary["subscription"])
    if (event.source, event.topic) != (rule.source, rule.topic):
        return "unrelated"
    if event.received_at > clock:
        return "unavailable"
    if event.known > CUTOFF:
        return "after_cutoff"
    if clock < CUTOFF or clock.timestamp() < state["watermark"]:
        return "out_of_order"
    payload = event.model_dump(mode="json", exclude={"received_at"})
    for old in reversed(state["accepted"]):
        if old["observed_at"] != payload["observed_at"]:
            continue
        if old["revision"] == event.revision:
            return "duplicate" if old == payload else "conflict"
        if old["revision"] > event.revision:
            return "superseded"
        if event.published_at < datetime.fromisoformat(old["published_at"]):
            return "out_of_order"
        break
    if (clock-event.known).total_seconds() > rule.max_age_seconds:
        return "stale"
    if state["phase"] != "waiting":
        return "busy"
    if summary["wakes"] >= rule.max_wakes:
        return "wake_limit"
    state["accepted"].append(payload)
    summary["wakes"] += 1
    state.update(phase="ready", wake_through=summary["steps"]+rule.steps_per_wake,
                 trigger=digest(payload))
    return "wake"


def notify(root, mission_id, release, *, as_of):
    """Admit at most one wake. The host retries busy deliveries and drains pending work separately."""
    if (not isinstance(as_of, datetime) or as_of.utcoffset() is None or as_of.timestamp() > time()):
        raise ValueError("Expected an aware host replay time no later than now")
    event = Release.model_validate(release)
    store = MissionStore(root, mission_id)
    with store.writer():
        state = store.load_qah()
        s = state["summary"]
        if s["status"] != "running":
            return "terminal"
        if "subscription" not in s:
            return "unsubscribed"
        reason = stop_reason(state, store.cancelled(), time())
        if reason:
            if reason != "cancelled" and "timer_stop" not in state:
                state["timer_stop"] = reason
                store.save(state, "timer_stop", reason=reason)
            return reason
        result = _classify(state, event, as_of)
        if result in ("unrelated", "unavailable"):
            store.save(state, "timer_checked")
            return result
        state["watermark"] = max(state["watermark"], as_of.timestamp())
        fields = dict(outcome=result, as_of=as_of.astimezone(timezone.utc).isoformat())
        if result == "wake":
            fields.update(trigger=state["trigger"], release=event.model_dump(mode="json"),
                          wake_through=state["wake_through"])
        store.save(state, "notification", **fields)
        return result


def route(root, mission_ids, release, *, as_of):
    """Fan out only to the host allowlist. No cross-mission transaction is needed for redelivery."""
    from .experiments.registry import ExperimentBusy

    outcomes = {}
    for mid in dict.fromkeys(mission_ids):
        try:
            outcomes[mid] = notify(root, mid, release, as_of=as_of)
        except ExperimentBusy:
            outcomes[mid] = "busy"
    return outcomes
