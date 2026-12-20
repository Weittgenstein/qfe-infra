"""A bounded, offline Quant Agent Harness for the six-trial Lab mission."""
from collections.abc import Mapping
from datetime import datetime, timezone
from hashlib import file_digest
from importlib.metadata import version
from os import getpid
import re
from time import time
from typing import Protocol
from uuid import uuid4
from weakref import ref

from pydantic import ConfigDict, Field, ValidationError

from .coordination import ReviewPair, ReviewView, handoff, review_view
from .experiments.archive import canonical, digest, revision
from .lab import VERSION, synthetic_tools
from .lab.contract import Attempt, Positive, Result, Strict
from .mission_clock import elapsed, start_timer
from .mission_store import MissionStore
from .research_memory import CUTOFF, ContextLimit, Mode, ResearchMemory, remember_attempts
from .research_mission import FACTORS, VERDICTS, ResearchPolicy, ResearchTask, audit
from .wake import Subscription, budget_status

REASON = "Insufficient train Rank IC dates: 0 < 5"
PLAN = ("declare", "batch", "show", "remaining", "replay", "show", "finish")


class Budget(Strict):
    context_bytes: Positive = 768
    memory_mode: Mode = "combined"
    steps: Positive = 12
    calls: int = Field(default=10, ge=0, le=32)
    attempts: int = Field(default=12, ge=0, le=12)
    tokens: Positive = 4096
    seconds: float = Field(default=90, gt=0)


class Observation(Strict):
    actions: tuple[str, ...]
    pending: int
    succeeded: int
    failed: int
    calls_left: int
    attempts_left: int
    tokens_left: int
    steps_left: int
    data_cutoff: str = CUTOFF.isoformat()
    knowledge_at: str = ""
    seconds_left: float = 0.
    permissions: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()


class ResearchView(Observation):
    direction: str
    primary: str | None = None
    effect: float | None = None
    adjusted: float | None = None


class WakeView(Observation):
    trigger: str
    revision: int
    wake_steps_left: int


class ResearchWakeView(ResearchView, WakeView):
    pass


class Decision(Strict):
    model_config = ConfigDict(revalidate_instances="always")
    action: str
    tokens: int = Field(ge=0)


class Model(Protocol):
    def decide(self, state: Observation) -> Decision: ...


class Scripted:
    def __init__(self, actions=PLAN):
        self.sequence = tuple(actions)
        self.actions = iter(self.sequence)

    def decide(self, state):
        return Decision(action=next(self.actions, "stop"), tokens=0)


class LocalModel:
    """Greedy decoding over a single action letter using a local GGUF."""
    def __init__(self, path):
        from llama_cpp import Llama
        with open(path, "rb") as stream:
            self.sha256 = file_digest(stream, "sha256").hexdigest()
        self.llm = Llama(model_path=str(path), n_ctx=512, n_threads=2, n_threads_batch=2,
                         seed=42, verbose=False)

    def decide(self, state):
        letters = dict(zip("ABCDE", state.actions))
        options = "\n".join(f"{k}. {v}" for k, v in letters.items())
        prompt = ("<|im_start|>user\nFinish all six fixed trials and verify their replay. "
                  "A batch runs two trials. Remaining runs all pending trials. Show checks evidence. "
                  "Choose one letter.\n" + state.model_dump_json(exclude={"actions"}) +
                  "\n" + options + "<|im_end|>\n<|im_start|>assistant\n")
        if isinstance(state, ResearchView):
            goal = ("Choose a primary factor/horizon for the requested Rank IC sign before any tests. "
                    "Run all trials and verify replay. For the verdict use inconclusive if adjusted p > .05 "
                    "or effect missing. Otherwise choose supported for matching sign, contradicted for opposite.")
            prompt = ("<|im_start|>user\n" + goal + "\n" + state.model_dump_json(exclude={"actions"}) +
                      "\n" + options + "\nChoose one letter.<|im_end|>\n<|im_start|>assistant\n")
        if state.actions == VERDICTS:
            prior = ""
            if isinstance(state, ReviewView) and state.prior_proposal is not None:
                prior = f"Your earlier proposal was {state.prior_proposal}. Recheck it independently. "
            prompt = (f"<|im_start|>user\nTest {state.primary}: expected {state.direction} Rank IC. "
                      f"Observed mean={state.effect}, adjusted p={state.adjusted}. "
                      f"{prior}"
                      "If p exceeds 0.05 or mean is missing the evidence is inconclusive. "
                      "Only a significant result can support or contradict the sign. "
                      "Choose one letter.\n" + options + "<|im_end|>\n<|im_start|>assistant\n")
        return self.choose(prompt, letters, state.tokens_left)

    def choose(self, prompt, letters, tokens_left):
        """Constrain local inference to one terminal from a host-provided letter menu."""
        from llama_cpp import LlamaGrammar
        tokens = self.llm.tokenize(prompt.encode(), special=True)
        if len(tokens) + 1 > min(tokens_left, self.llm.n_ctx()):
            raise _InsufficientContext("budget_exhausted")
        grammar = LlamaGrammar.from_string('root ::= [' + ''.join(letters) + ']', verbose=False)
        result = self.llm.create_completion(tokens, max_tokens=1, temperature=0, grammar=grammar)
        try:
            action = letters.get(result["choices"][0]["text"], "invalid")
        except (IndexError, KeyError, TypeError):
            action = "invalid"
        return Decision(action=action, tokens=result["usage"]["total_tokens"])


class _Stop(Exception):
    pass


class _InsufficientContext(_Stop):
    """The local prompt was rejected before invoking the model."""


def _reported_tokens(reply) -> int | None:
    """Read only a strict, nonnegative token count from an untrusted reply."""
    try:
        used = reply.get("tokens") if isinstance(reply, Mapping) else getattr(reply, "tokens", None)
    except Exception:
        return None
    return used if type(used) is int and used >= 0 else None


def _choose_menu(store, state, model, prompt, letters):
    """Journal one bounded choice. Resume a confirmed receipt without incurring another call."""
    s = state["summary"]
    limits = s["budget"]
    if (any(s[key] >= limits[key] for key in ("steps", "calls", "attempts", "tokens"))
            or len(prompt.encode()) > limits["context_bytes"]):
        return "budget_exhausted"
    s["calls"] += 1
    s["attempts"] += 1
    state["phase"] = "inference"
    store.save(state, "intent", prompt=prompt, letters=letters)
    try:
        reply = model.choose(prompt, letters.copy(), limits["tokens"] - s["tokens"])
    except _InsufficientContext:
        return "budget_exhausted"
    except Exception:
        s["usage_unknown"] = True
        return "model_error"
    count = _reported_tokens(reply)
    if count is None:
        s["usage_unknown"] = True
        return "invalid_usage"
    s["tokens"] += count
    if s["tokens"] > limits["tokens"]:
        return "budget_exhausted"
    try:
        choice = Decision.model_validate(reply)
    except ValueError:
        return "invalid_decision"
    if choice.action not in letters.values() or choice.tokens != count:
        return "denied"
    state.update(phase="confirmed", pending=choice.action)
    store.save(state, "receipt", action=choice.action, tokens=count)
    return None


def _run_menu(store, state, model, *, count, max_steps, question, grade, fingerprint):
    """Resolve an exclusive, read-only research mission against frozen evidence."""
    s = state["summary"]
    if s["status"] != "running":
        store.export(s)
        return s
    target = s["steps"] + max_steps
    while True:
        reason, s["seconds"] = budget_status(state, store.cancelled(), time())
        if state["phase"] == "inference":
            s["usage_unknown"] = True
            reason = reason or "interrupted_inference"
        if reason:
            break
        if fingerprint() != s["evidence_sha256"]:
            reason = "evidence_changed"
            break
        if s["steps"] == count:
            try:
                proposal, s["errors"] = grade(s["actions"])
            except (ValueError, ArithmeticError, TypeError):
                reason = "invalid_evidence"
                break
            reason, s["seconds"] = budget_status(state, store.cancelled(), time())
            if reason is None:
                if s["errors"]:
                    reason = "rejected"
                else:
                    reason = "completed"
                    state["approved"] = proposal
            break
        if s["steps"] == target:
            return s
        if state["phase"] == "ready":
            reason = _choose_menu(store, state, model, *question(s["actions"]))
            if reason:
                break
            continue
        if state["phase"] != "confirmed":
            raise ValueError("Unknown menu checkpoint")
        s["actions"].append(state.pop("pending"))
        s["steps"] += 1
        state["phase"] = "ready"
        store.save(state, "applied", action=s["actions"][-1])
    s["status"] = reason
    store.save(state, "terminal", status=reason)
    store.export(s)
    return s


def _checked_decision(model, view, summary, budget):
    """Account for reported usage even if the rest of a model reply is unusable."""
    try:
        reply = model.decide(view)
        used = _reported_tokens(reply)
        if used is not None:
            summary["tokens"] += used
            summary["tokens_complete"] = True
            if summary["tokens"] > budget.tokens:
                raise _Stop("budget_exhausted")
        decision = Decision.model_validate(reply)
    except _Stop as exc:
        if str(exc) == "budget_exhausted":
            if isinstance(exc, _InsufficientContext):
                summary["tokens_complete"] = True
            raise
        raise _Stop("model_error") from None
    except ValidationError:
        raise _Stop("invalid_action") from None
    except Exception:
        raise _Stop("model_error") from None
    if not summary["tokens_complete"] or decision.tokens != used:
        raise _Stop("invalid_action")
    return decision


def _require(ok):
    if not ok:
        raise _Stop("evidence_mismatch")


def _audit_receipt(tools, summary, payload, request_id, receipt):
    # The host can consult the bounded journal. No journal access is exposed to the model.
    events = tools.events()
    _require(len(events) == summary["calls"])
    event = events[-1]
    summary["attempts"] = sum(e["attempts"] for e in events)
    _require(event["id"] == receipt.event_id == receipt.calls_used == summary["calls"]
             and event["request_id"] == receipt.request_id == request_id
             and event["caller"] == receipt.caller_id == tools.caller.caller_id
             and event["operation"] == receipt.operation == payload["operation"]
             and receipt.mission_id == tools.mission.mission_id
             and receipt.attempts_started == event["attempts"]
             and receipt.attempts_used == summary["attempts"])
    if receipt.status == "ok":
        _require(receipt.error is None and receipt.result is not None
                 and event["status"] == ("cached" if receipt.cached else "ok")
                 and event["experiment_id"] == receipt.result.experiment_id
                 and event["result_hash"] == digest(receipt.result.model_dump()))
    else:
        _require(receipt.error == event["status"] and receipt.result is None and event["result_hash"] is None)
    return event


def _request(action, key, tag):
    payload = dict(version=VERSION, operation=action, idempotency_key=tag)
    if action == "declare":
        return dict(payload, dataset="synthetic_42", factors=list(FACTORS), horizons=[1, 5],
                    hypothesis="短期反转与中长期动量对未来收益排序的解释力不同",
                    embargo=2, round_trip_bps=10)
    if action == "show":
        del payload["idempotency_key"]
    if action in ("batch", "remaining"):
        payload.update(operation="run", limit=2 if action == "batch" else None)
    return dict(payload, experiment_id=key)


def _check_history(result):
    _require(result.complete and (result.succeeded, result.failed) == (4, 2)
             and len(result.attempts) == len({a.id for a in result.attempts}) == 12)
    for i, (first, replay) in enumerate(zip(result.attempts[:6], result.attempts[6:]), 1):
        failure = result.trials[i-1].factor == "MOM_252_21"
        _require(first.number == replay.number == i and first.mode == "run"
                 and replay.mode == "replay" and replay.matched and replay.reference_id == first.id
                 and first.status == replay.status == ("failed" if failure else "succeeded")
                 and first.reason == replay.reason == (REASON if failure else None)
                 and first.outcome_hash and first.outcome_hash == replay.outcome_hash
                 and first.daily_sha256 == replay.daily_sha256 and first.metrics == replay.metrics)


def _advance(action, result, history, summary, charge):
    """Validate the effect before allowing the next set of choices."""
    if action == "declare":
        key = result.experiment_id
        _require(summary.get("package_sha256", result.package_sha256) == result.package_sha256)
        summary.update(experiment_id=key, package_sha256=result.package_sha256,
                       input_sha256=result.input_sha256)
        _require([(t.factor, t.horizon) for t in result.trials] ==
                 [(factor, h) for factor in FACTORS for h in (1, 5)]
                 and (result.train_end, result.validation_end, result.embargo, result.round_trip_bps)
                 == ("2021-09-10", "2021-12-03", 2, 10))
    _require(result.experiment_id == summary["experiment_id"] and result.input_sha256 == summary["input_sha256"]
             and result.package_sha256 == summary["package_sha256"])
    if action == "show":
        _require(result.attempts == history)
    else:
        _require(len(result.attempts) == charge)
        history.extend(result.attempts)
    _require(result.pending == list(range(min(len(history), 6)+1, 7)))
    if action == "replay":
        _require(result.replay_matched)
        return ("show",)
    if len(history) == 12:
        _check_history(result)
        summary.update(succeeded=result.succeeded, failed=result.failed, replay_matched=True,
                       evidence=[a.model_dump(exclude={"metrics"}) for a in history])
        return ("finish",)
    if action == "declare":
        return ("batch", "show")
    if not result.pending:
        return ("replay",) if action == "show" else ("replay", "show")
    if action != "show":
        return ("show",)
    return ("batch",) if not history else ("remaining", "batch")


def _model_identity(model):
    identity = dict(model=type(model).__name__)
    if isinstance(model, LocalModel):
        identity.update(model_sha256=model.sha256, llama_cpp_python=version("llama-cpp-python"))
    if isinstance(model, Scripted):
        identity.update(script_sha256=digest(model.sequence))
    return identity


_INSTANCES = {}


def _instance_id(model):
    """Keep unversioned adapters usable in-process without serializing their attributes."""
    key = (getpid(), id(model))
    # A weak reference works for unhashable adapters and retires the nonce before ID reuse.
    try:
        handle = ref(model, lambda _: _INSTANCES.pop(key, None))
    except TypeError:
        raise ValueError("Adapter requires configuration_sha256 or weak reference support") from None
    return _INSTANCES.setdefault(key, (handle, uuid4().hex))[1]


def _identity(model):
    identity = _model_identity(model)
    if isinstance(model, ReviewPair):
        identity.update(mode=model.mode, researcher=_identity(model.researcher), reviewer=_identity(model.second))
    if type(model) not in (LocalModel, Scripted, ResearchPolicy, ReviewPair):
        custom = dict(module=type(model).__module__, qualname=type(model).__qualname__)
        missing = object()
        checksum = getattr(model, "configuration_sha256", missing)
        if checksum is missing:
            custom.update(instance=_instance_id(model))
        elif type(checksum) is str and re.fullmatch("[0-9a-f]{64}", checksum):
            custom.update(configuration_sha256=checksum)
        else:
            raise ValueError("Expected a lowercase SHA-256 digest in configuration_sha256")
        identity["custom_adapter"] = custom
    return identity


def create_mission(root, model, *, budget=Budget(), read_only=False, expires_at=None,
                   research: ResearchTask | None = None, subscription: Subscription | None = None):
    """Bind the adapter, host grants, expiry and budgets before the first decision."""
    if type(read_only) is not bool:
        raise ValueError("Expected a boolean read_only flag")
    budget = Budget.model_validate(budget.model_dump())
    if expires_at is not None and (not isinstance(expires_at, datetime) or expires_at.utcoffset() is None):
        raise ValueError("Expected aware mission expiry")
    if research is not None:
        research = ResearchTask.model_validate(research)
    elif isinstance(model, ReviewPair):
        raise ValueError("Review requires a research task")
    if subscription is not None:
        subscription = Subscription.model_validate(subscription)
    identity = _identity(model)
    current = revision()
    run_id = uuid4().hex
    mission_id = "m_" + run_id
    store = MissionStore(root, mission_id, create=True)
    tools = synthetic_tools(store.path / "lab", caller_id="qah", read_only=read_only)
    ResearchMemory(store.path / "memory.sqlite3")
    summary = dict(kind="qah.v1", run_id=run_id, mission_id=mission_id, **identity, status="running",
                   package_sha256=current["package_sha256"], versions=current["versions"],
                   permissions=sorted(tools.permissions), budget=budget.model_dump(), model_cost_usd=0.0,
                   calls=0, attempts=0, tokens=0, tokens_complete=True, steps=0,
                   expires_at=expires_at.timestamp() if expires_at else None)
    state = dict(summary=summary, timer=start_timer(), start=time(), read_only=read_only, phase="ready", history=[],
                 actions=["declare"], pending=6, succeeded=0, failed=0, journal_hash=digest([]))
    if research is not None:
        summary["task"] = research.model_dump()
        state["actions"] = research.choices()
    if subscription is not None:
        summary.update(subscription=subscription.model_dump(), wakes=0)
        state.update(phase="waiting", accepted=[], watermark=CUTOFF.timestamp())
    store.save(state, "created", mission_id=mission_id)
    return mission_id


def mission_status(root, mission_id):
    store = MissionStore(root, mission_id)
    state = store.load_qah(allow_allocation=True)
    summary = state["summary"]
    if summary["status"] == "running":
        return dict(summary, phase=state["phase"], cancel_requested=store.cancelled())
    return summary


def cancel_mission(root, mission_id):
    """Signal cancellation. The worker reconciles any in-flight effect before stopping."""
    store = MissionStore(root, mission_id)
    store.load_qah(allow_allocation=True)
    store.cancel()
    return mission_status(root, mission_id)


class _Worker:
    def __init__(self, store, state, model):
        self.store, self.state, self.model = store, state, model
        self.summary = state["summary"]
        self.budget = Budget.model_validate(self.summary["budget"])
        self.tools = synthetic_tools(store.path / "lab", caller_id="qah", read_only=state["read_only"])
        self.memory = ResearchMemory(store.path / "memory.sqlite3")

    def check(self):
        now = time()
        reason, spent = budget_status(self.state, self.store.cancelled(), now)
        if reason:
            raise _Stop(reason)
        return self.budget.seconds-spent

    def decide(self):
        s, b, state = self.summary, self.budget, self.state
        if s["steps"] >= b.steps or s["tokens"] >= b.tokens:
            raise _Stop("budget_exhausted")
        base = Observation(actions=tuple(state["actions"]), pending=state["pending"], succeeded=state["succeeded"],
                           failed=state["failed"], calls_left=b.calls-s["calls"], attempts_left=b.attempts-s["attempts"],
                           tokens_left=b.tokens-s["tokens"], steps_left=b.steps-s["steps"],
                           permissions=tuple(s["permissions"]), seconds_left=round(self.check(), 3))
        if "task" in s:
            primary = s.get("analysis", {}).get("primary", {})
            base = ResearchView(**base.model_dump(), direction=s["task"]["direction"],
                                primary=s.get("preregistration", {}).get("primary"),
                                effect=primary.get("mean"), adjusted=primary.get("p_holm"))
        if "subscription" in s:
            view_type = ResearchWakeView if "task" in s else WakeView
            rule = s["subscription"]
            window = state["wake_through"]-s["steps"]
            future = (rule["max_wakes"]-s["wakes"])*rule["steps_per_wake"]
            fields = base.model_dump()
            fields["steps_left"] = min(base.steps_left, window+future)
            base = view_type(**fields, trigger=state["trigger"], wake_steps_left=min(base.steps_left, window),
                             revision=state["accepted"][-1]["revision"])
        pair = isinstance(self.model, ReviewPair)
        reviewing = pair and "handoff" in s
        if reviewing:
            try:
                view = review_view(s, self.tools, b.tokens-s["tokens"])
            except (ValueError, KeyError, OSError):
                raise _Stop("evidence_mismatch") from None
            if len(view.model_dump_json().encode()) > b.context_bytes:
                raise _Stop("context_exhausted")
            adapter = self.model.second
        else:
            try:
                view = self.memory.assemble(s["run_id"], cutoff=CUTOFF, as_of=datetime.now(timezone.utc),
                                            topic="MOM_252_21", mode=b.memory_mode, byte_limit=b.context_bytes, base=base)
            except ContextLimit:
                raise _Stop("context_exhausted") from None
            adapter = self.model.researcher if pair else self.model
        s["steps"] += 1
        s["tokens_complete"] = False
        state["phase"] = "inference"
        self.store.save(state, "observation", model_call_id=f"{s['run_id']}-{s['steps']}",
                        role="review" if reviewing else "research", state=view.model_dump())
        self.check()
        decision = _checked_decision(adapter, view, s, b)
        self.check()
        action = decision.action
        if action == "stop":
            raise _Stop("stopped")
        if action not in state["actions"] or action not in view.actions:
            raise _Stop("invalid_action")
        if "task" in s and "preregistration" not in s:
            plan = ResearchTask(**s["task"]).plan(action)
            s["preregistration"] = plan
            action = "declare"
        elif action in VERDICTS:
            if not reviewing:
                s["proposed_conclusion"] = action
            if pair and not reviewing:
                s["handoff"] = handoff(s)
                s["handoff_sha256"] = digest(s["handoff"])
                state.update(phase="ready")
                self.store.save(state, "handoff", record=s["handoff"], checksum=s["handoff_sha256"],
                                tokens=decision.tokens, proposal=action)
                return
            if reviewing:
                s["review"] = action
                s["conflict"] = action != s["proposed_conclusion"]
                if s["conflict"]:
                    self.store.save(state, "review_conflict", action=action, tokens=decision.tokens,
                                    checksum=s["handoff_sha256"])
                    raise _Stop("review_conflict")
            if action != s["analysis"]["decision"]:
                self.store.save(state, "rejected_conclusion", action=action, tokens=decision.tokens)
                raise _Stop("unsupported_conclusion")
            s["conclusion"] = action
            action = "finish"
        state.update(phase="decided", action=action, retry=0,
                     charge={"batch": 2, "remaining": state["pending"], "replay": 6}.get(action, 0))
        self.store.save(state, "decision", action=decision.action, tokens=decision.tokens,
                        handoff_sha256=s.get("handoff_sha256") if reviewing else None,
                        plan=s.get("preregistration") if action == "declare" else None)

    def intent(self):
        s, state = self.summary, self.state
        self.check()
        if state["action"] == "finish":
            raise _Stop("completed")
        if s["calls"] >= self.budget.calls or s["attempts"]+state["charge"] > self.budget.attempts:
            raise _Stop("budget_exhausted")
        payload = _request(state["action"], s.get("experiment_id"), f"step{s['steps']}")
        if state["action"] == "declare" and "task" in s:
            payload.update(dataset=s["task"]["dataset"], hypothesis=canonical(s["preregistration"]))
        request_id = f"call{s['calls']+1}"
        state.update(phase="intent", request=dict(payload, request_id=request_id))
        self.store.save(state, "intent", request_id=request_id, operation=payload["operation"], checksum=digest(payload))

    def dispatch(self):
        s, state = self.summary, self.state
        request = state["request"]
        events = self.tools.events()
        _require(len(events) in (s["calls"], s["calls"]+1) and digest(events[:s["calls"]]) == state["journal_hash"])
        recovered = len(events) > s["calls"]
        if not recovered:
            self.check()
            try:
                receipt = self.tools.call(request)
            except Exception:
                recovered = True
        if recovered:
            # Never submit an outstanding request twice, including after a lost return value.
            try:
                receipt = self.tools.recover(request)
            except ValueError:
                raise _Stop("unknown_effect") from None
            if receipt is None:
                raise _Stop("unknown_effect")
        s["calls"] += 1
        event = _audit_receipt(self.tools, s, request, request["request_id"], receipt)
        state["journal_hash"] = digest(self.tools.events())
        state.update(phase="received", receipt=receipt.model_dump(), received_at=datetime.now(timezone.utc).isoformat())
        self.store.save(state, "receipt", event_id=event["id"], request_id=request["request_id"],
                        error=receipt.error, result_hash=event["result_hash"], attempts=event["attempts"],
                        recovered=recovered)

    def apply(self):
        s, state = self.summary, self.state
        receipt = state["receipt"]
        if receipt["status"] == "error":
            if not receipt["retryable"] or state["retry"] or receipt["attempts_started"]:
                raise _Stop(receipt["error"] or "tool_error")
            state.update(phase="decided", retry=1)
            self.store.save(state, "retry")
            return
        _require(receipt["attempts_started"] == state["charge"])
        result = Result.model_validate(receipt["result"])
        history = [Attempt.model_validate(a) for a in state["history"]]
        actions = _advance(state["action"], result, history, s, state["charge"])
        if "task" in s and actions == ("finish",):
            try:
                s["analysis"] = audit(self.tools, s)
            except (ValueError, KeyError, OSError):
                raise _Stop("evidence_mismatch") from None
            actions = VERDICTS
        if state["action"] != "show":
            remember_attempts(self.memory, s["run_id"], result, datetime.fromisoformat(state["received_at"]))
        state.update(phase="ready", actions=actions, history=[a.model_dump() for a in history],
                     pending=len(result.pending), succeeded=result.succeeded, failed=result.failed)
        del state["receipt"]
        self.store.save(state, "applied", event_id=receipt["event_id"])

    def run(self, max_steps):
        state, s = self.state, self.summary
        initial = s["steps"]
        author = self.model.researcher if isinstance(self.model, ReviewPair) else self.model
        if isinstance(author, Scripted):
            author.actions = iter(author.sequence[initial:])
        if isinstance(self.model, ReviewPair) and isinstance(self.model.reviewer, Scripted):
            self.model.reviewer.actions = iter(self.model.reviewer.sequence)
        try:
            if state["phase"] == "inference":
                s.setdefault("tokens_complete", False)
                raise _Stop("unknown_inference")
            prior = self.tools.events()
            _require(digest(prior[:s["calls"]]) == state["journal_hash"]
                     and (state["phase"] == "intent" or len(prior) == s["calls"]))
            while True:
                if state["phase"] in ("ready", "waiting"):
                    self.check()
                    if "subscription" in s and s["steps"] >= state.get("wake_through", 0):
                        if s["steps"] >= self.budget.steps or s["tokens"] >= self.budget.tokens:
                            raise _Stop("budget_exhausted")
                        if s["wakes"] >= s["subscription"]["max_wakes"]:
                            raise _Stop("wake_limit")
                        state["phase"] = "waiting"
                        self.store.save(state, "waiting")
                        return mission_status(self.store.path.parent, s["mission_id"])
                    if max_steps is not None and s["steps"]-initial >= max_steps:
                        return mission_status(self.store.path.parent, s["mission_id"])
                    self.decide()
                elif state["phase"] == "decided":
                    self.intent()
                elif state["phase"] == "intent":
                    self.dispatch()
                elif state["phase"] == "received":
                    self.apply()
                else:
                    raise _Stop("invalid_checkpoint")
        except _Stop as end:
            if str(end) == "unknown_effect":
                events = self.tools.events()
                s.update(calls=len(events), attempts=sum(e["attempts"] for e in events))
            s.update(status=str(end), elapsed_seconds=max(0., elapsed(state, time())))
            state["phase"] = "terminal"
            self.store.save(state, "terminal", status=str(end))
            self.store.export(s)
            return s


def resume_mission(root, mission_id, model: Model, *, max_steps=None, read_only=False):
    """Reattach one worker. A client may restrict permissions but cannot expand them."""
    if type(read_only) is not bool:
        raise ValueError("Expected a boolean read_only flag")
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("Expected positive step limit")
    store = MissionStore(root, mission_id)
    with store.writer():
        state = store.load_qah()
        summary = state["summary"]
        if summary["status"] != "running":
            store.export(summary)
            return summary
        if read_only and not state["read_only"]:
            raise PermissionError("Read-only client cannot resume a writing mission")
        identity = _identity(model)
        if (summary.get("custom_adapter") != identity.get("custom_adapter")
                or any(summary.get(k) != v for k, v in identity.items())):
            raise ValueError("Adapter differs from mission")
        # A failed Lab run is a recorded effect. Reject incompatible workers before
        # consuming a decision or making an otherwise resumable mission terminal.
        current = revision()
        for field in ("package_sha256", "versions"):
            # Older runs first recorded the source digest at declaration.
            if field not in summary and "kind" not in summary:
                continue
            if summary.get(field) != current[field]:
                raise ValueError(f"Mission environment changed: {field}")
        if not (store.path / "memory.sqlite3").is_file() or not list((store.path / "lab").glob("*/lab.sqlite3")):
            raise ValueError("Missing mission evidence")
        return _Worker(store, state, model).run(max_steps)


def run_mission(root, model: Model, *, budget=Budget(), read_only=False):
    """Start a fresh durable mission with a trusted zero-cost local adapter."""
    mission_id = create_mission(root, model, budget=budget, read_only=read_only)
    return resume_mission(root, mission_id, model)
