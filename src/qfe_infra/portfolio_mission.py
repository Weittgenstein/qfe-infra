"""LLM10. Host-owned synthetic accounts with bounded, restartable allocation proposals."""
from dataclasses import asdict, dataclass
from math import sqrt
from time import time
from typing import Literal
from uuid import uuid4

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from .accounts.sleeves import NAMES, REQUESTS, journal, metrics, plan, replay, synthetic
from .experiments.archive import canonical, digest, revision
from .lab.contract import Digest, Strict
from .mission_clock import elapsed, start_timer
from .mission_store import MissionStore
from .qah import Budget, LocalModel, _model_identity, _Stop
from .wake import stop_reason

Rule = Literal["fixed", "minimum", "reduce", "expand"]
DEFAULT = Budget(steps=13, calls=0, attempts=0)


class AllocationView(Strict):
    as_of: str
    request: Digest
    nav_cents: int
    cash_cents: int
    observations: int
    vol_bps: tuple[int, ...]
    steps_left: int
    tokens_left: int
    actions: tuple[Rule, ...] = tuple(REQUESTS)
    permissions: tuple[()] = ()


class Intent(Strict):
    model_config = ConfigDict(revalidate_instances="always")
    as_of: str
    request: Digest
    rule: Rule
    tokens: int = Field(ge=0)


@dataclass(frozen=True)
class Constant:
    rule: Rule

    def propose(self, view):
        return Intent(request=view.request, as_of=view.as_of, rule=self.rule, tokens=0)


def threshold(vol_bps):
    """Deterministic reading of the model instruction on the observed account."""
    return "reduce" if max(vol_bps) > 1200 else "minimum"


def volatilities(ctx):
    return tuple(round(10000*sqrt(r[j])) for j, r in enumerate(ctx.covariance))


def allocation_prompt(view):
    return ("<|im_start|>user\nChoose one simulated allocation. Prefer low variance with 45% "
            "exposure. Reduce exposure if annual volatility exceeds 1200 bp. "
            "Close target cap 48%. Annual volatility in basis points for "
            + ", ".join(NAMES) + " in order.\n"
            + view.model_dump_json(exclude={"actions", "permissions", "request"})
            + "\nA. fixed equal budgets 45%\nB. minimum variance 45%\n"
            "C. minimum variance 25%\nD. minimum variance 60%\n"
            "Choose one letter.<|im_end|>\n<|im_start|>assistant\n")


class PortfolioModel(LocalModel):
    def propose(self, view):
        letters = dict(zip("ABCD", view.actions, strict=True))
        prompt = allocation_prompt(view)
        answer = self.choose(prompt, letters, view.tokens_left)
        return dict(request=view.request, as_of=view.as_of, rule=answer.action, tokens=answer.tokens)


def _adapter(model):
    identity = _model_identity(model)
    if type(model) is Constant:
        identity.update(asdict(model))
    elif type(model) is not PortfolioModel:
        identity.update(module=type(model).__module__, adapter_sha256=TypeAdapter(Digest).validate_python(
            getattr(model, "configuration_sha256", None), strict=True))
    return identity


def _authorize(simulation):
    if simulation is not True:
        raise PermissionError("Requires explicit simulation permission")


def _tape(seed):
    days = synthetic(seed)
    checksum = digest([(str(s.day), {k: str(v) for k, v in s.opens.items()},
                        {k: str(v) for k, v in s.closes.items()}) for s in days])
    return days, checksum


def start_portfolio(root, model, *, simulation=False, seed=21401, budget=DEFAULT):
    _authorize(simulation)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Expected a synthetic data seed")
    budget = Budget.model_validate(budget.model_dump())
    if budget.calls or budget.attempts:
        raise ValueError("This simulation has no external tool or research permissions")
    _, checksum = _tape(seed)
    mid = "m_"+uuid4().hex
    summary = dict(mission_id=mid, kind="allocation.v1", status="running", seed=seed,
                   input_sha256=checksum, package_sha256=revision()["package_sha256"],
                   adapter=_adapter(model), permissions=["simulation"], expires_at=None,
                   steps=0, tokens=0, tokens_complete=True, calls=0, attempts=0,
                   model_cost_usd=0., budget=budget.model_dump())
    state = dict(summary=summary, timer=start_timer(), start=time(), decisions=[], phase="ready")
    MissionStore(root, mid, create=True).save(state, "created", mission_id=mid)
    return mid


class _Pause(Exception):
    pass


def _export(store, state):
    if "ledger" in state:
        path = store.path/"ledger.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(canonical(state["ledger"]))
        temp.replace(path)
    store.export(state["summary"])


def allocation_view(ctx, request, budget, s):
    if s["steps"] >= budget.steps or s["tokens"] >= budget.tokens:
        raise _Stop("budget_exhausted")
    view = AllocationView(as_of=ctx.day, request=request, nav_cents=ctx.nav,
                          cash_cents=ctx.cash, observations=ctx.observations,
                          vol_bps=volatilities(ctx),
                          steps_left=budget.steps-s["steps"], tokens_left=budget.tokens-s["tokens"])
    if len(view.model_dump_json().encode()) > budget.context_bytes:
        raise _Stop("context_exhausted")
    return view


def checked_intent(model, view, budget, s, check):
    """Apply the same token, schema and freshness checks with or without persistence."""
    try:
        # Retain host evidence even if a Python adapter mutates its copy of a frozen model.
        reply = model.propose(view.model_copy(deep=True))
        used = reply.get("tokens") if type(reply) is dict else getattr(reply, "tokens", None)
        if type(used) is int and used >= 0:
            s["tokens"] += used
            s["tokens_complete"] = True
        intent = Intent.model_validate(reply)
        if not s["tokens_complete"] or intent.tokens != used:
            raise _Stop("invalid_intent")
    except ValidationError:
        raise _Stop("invalid_intent") from None
    except _Stop as exc:
        if str(exc) in {"budget_exhausted", "invalid_intent"}:
            raise
        raise _Stop("model_error") from None
    except Exception:
        raise _Stop("model_error") from None
    check()
    if s["tokens"] > budget.tokens:
        raise _Stop("budget_exhausted")
    if intent.as_of != view.as_of or intent.request != view.request:
        raise _Stop("stale_intent")
    return intent


def infer_allocation(model, ctx, request, budget, store, state, check):
    """Common QAH decision boundary. The caller controls authorization and all effects."""
    s = state["summary"]
    view = allocation_view(ctx, request, budget, s)
    state["phase"] = "inference"
    s["steps"] += 1
    s["tokens_complete"] = False
    store.save(state, "observation", view=view.model_dump(),
               model_call_id=f"{s['mission_id']}-{s['steps']}")
    check()
    return checked_intent(model, view, budget, s, check)


def resume_portfolio(root, mid, model, *, simulation=False, max_steps=None):
    """Rebuild solely from committed proposals. Never reissue an uncertain model call."""
    _authorize(simulation)
    if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
        raise ValueError("Expected positive step limit")
    store = MissionStore(root, mid)
    with store.writer():
        state = store.load()
        s = state["summary"]
        if s.get("kind") != "allocation.v1" or s["adapter"] != _adapter(model):
            raise ValueError("Wrong mission or adapter")
        if s["status"] != "running":
            _export(store, state)
            return s
        days, checksum = _tape(s["seed"])
        budget = Budget.model_validate(s["budget"])
        index, prior = 0, len(state["decisions"])

        def check():
            reason = stop_reason(state, store.cancelled(), time())
            if reason:
                raise _Stop(reason)

        def decide(ctx):
            nonlocal index
            check()
            request = digest([mid, index, asdict(ctx)])
            if index < prior:
                saved = state["decisions"][index]
                intent = Intent.model_validate(saved["intent"])
                confirmed = plan(ctx, intent.rule)
                if (intent.request != request or intent.as_of != ctx.day
                        or confirmed.rejection != saved["rejection"]
                        or list(confirmed.weights) != saved["weights"]
                        or digest(asdict(confirmed)) != saved["plan_sha256"]):
                    raise _Stop("evidence_mismatch")
                index += 1
                return intent.rule
            if max_steps is not None and index-prior >= max_steps:
                raise _Pause
            intent = infer_allocation(model, ctx, request, budget, store, state, check)
            result = plan(ctx, intent.rule)
            entry = dict(intent=intent.model_dump(), plan_sha256=digest(asdict(result)),
                         rejection=result.rejection, weights=result.weights)
            state["decisions"].append(entry)
            state["phase"] = "ready"
            store.save(state, "allocation", **entry)
            index += 1
            return intent.rule

        try:
            if state["phase"] == "inference":
                raise _Stop("unknown_inference")
            if (state["phase"] != "ready" or s["steps"] != prior or checksum != s["input_sha256"]
                    or s["permissions"] != ["simulation"] or s["calls"] or s["attempts"]
                    or budget.calls or budget.attempts or prior > budget.steps or s["tokens"] > budget.tokens
                    or not s["tokens_complete"] or s["tokens"] != sum(Intent.model_validate(row["intent"]).tokens
                                                                    for row in state["decisions"])
                    or s["package_sha256"] != revision()["package_sha256"]):
                raise _Stop("evidence_mismatch")
            run = replay(days, decide)
            check()
            plans = [r.plan for r in run.ledger if r.plan]
            if (index != len(state["decisions"]) or [digest(asdict(p)) for p in plans] !=
                    [row["plan_sha256"] for row in state["decisions"]]):
                raise _Stop("evidence_mismatch")
            state["ledger"] = journal(run)
            s.update(metrics=metrics(run), ledger_sha256=digest(state["ledger"]),
                     threshold_matches=sum(p.intent == threshold(volatilities(p.context)) for p in plans),
                     choices=[p.intent for p in plans], rejections=[p.rejection for p in plans])
            s["status"] = "completed"
        except _Pause:
            return dict(s, phase="ready")
        except _Stop as exc:
            s["status"] = str(exc)
        except (ArithmeticError, ValueError, KeyError):
            s["status"] = "evidence_mismatch"
        s["elapsed_seconds"] = max(0., elapsed(state, time()))
        state["phase"] = "terminal"
        store.save(state, "terminal", status=s["status"])
        _export(store, state)
        return s
