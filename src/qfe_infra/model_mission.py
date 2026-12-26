"""LLM24. Fixed-scope estimation and calibration with auditable QAH decisions."""
from dataclasses import asdict, dataclass
from importlib.metadata import version
import json
from math import isfinite
from time import time
from uuid import uuid4

import numpy as np
from scipy.optimize import brentq

from .capabilities import discover
from .datasets.models import instant
from .econometrics.estimation import moments
from .economics.heterogeneous import Savings, rouwenhorst, stationary
from .experiments.archive import canonical, digest, revision
from .mission_clock import start_timer
from .mission_store import MissionStore
from .model_catalog import ModelTools, Request
from .qah import Budget, Decision, _identity, _run_menu
from .wake import budget_status

LIMITS = Budget(calls=5, attempts=5, steps=5, tokens=2048, context_bytes=1280, seconds=90.)
GRANT = ("model_research",)
_KIND = "model_fit.v1"


@dataclass(frozen=True)
class Study:
    """An entire research packet available at cutoff. The host fixes its split and units."""
    question: str
    values: tuple[float, ...]
    train: int
    as_of: str
    available_at: str

    def __post_init__(self):
        for field in ("as_of", "available_at"):
            object.__setattr__(self, field, instant(getattr(self, field)).isoformat())
        if instant(self.available_at) > instant(self.as_of):
            raise ValueError("Research data unavailable")
        if (type(self.values) is not tuple or type(self.train) is not int
                or len(self.values) > 4096 or any(type(x) not in (int, float)
                                                  or not -100 <= x <= 100 for x in self.values)):
            raise ValueError("Invalid study observations")
        if self.question == "saving":
            if len(self.values) != 2 or self.train != 1 or min(self.values) <= 0:
                raise ValueError("Require the mean and a separate validation median")
        elif self.question != "persistence" or not 8 <= self.train < len(self.values):
            raise ValueError("Require quarterly training observations followed by validation")

    def record(self):
        saving = self.question == "saving"
        tools = ModelTools(Request(self.as_of, self.question, "year" if saving else "quarter"))
        return dict(study=asdict(self), selection=tools.call("model_selection"),
                    unit="mean and median assets per annual wage" if saving else "quarterly growth in pp",
                    benchmark="fixed beta=.94" if saving else "frozen training mean")


def benchmark(case="persistence"):
    """Fixed synthetic fixtures. Validation outcomes are known to the research host."""
    clock = dict(as_of="2025-02-02T00:00:00Z", available_at="2025-02-01T00:00:00Z")
    if case == "saving":
        return Study(case, (1.5, .55), 1, **clock)
    if case not in ("weak", "persistence"):
        raise ValueError("Unknown exercise")
    path = [0.]
    for shock in np.random.default_rng(523).normal(0., .22, 35):
        path.append(float(.12 + .83*path[-1] + shock))
    return Study("persistence", tuple(path) if case == "persistence" else (.25,)*36, 24, **clock)


def _estimate(study):
    training = np.asarray(study.values[:study.train], float)
    x, y = training[:-1], training[1:]
    z = np.column_stack([np.ones_like(x), x])
    # Small variation can make the moment gradient tiny far from the slope.
    # Start at the least-squares solution of the original training regression.
    initial = np.linalg.lstsq(z, y, rcond=None)[0]
    fit = moments(lambda theta: z*(y-z@theta)[:, None], initial, lags=1)
    # Cross-check the finite-difference Jacobian against the analytic Gram matrix.
    eigenvalues = np.linalg.eigvalsh(z.T@z/len(x))
    ratio = float(eigenvalues[0]/eigenvalues[1])
    regular = bool(ratio > 1e-6 and eigenvalues[0] > 1e-10)
    diagnostics = fit.diagnostics
    if (regular != bool(diagnostics["regular"])
            or not np.allclose(diagnostics["singular_values"], eigenvalues[::-1], atol=1e-8, rtol=1e-8)):
        raise ArithmeticError("Jacobian disagreement")
    if not regular:
        return dict(status="weak", parameters=None, rank_ratio=ratio, losses=None)
    slope = (x-x.mean())@(y-y.mean())/((x-x.mean())@(x-x.mean()))
    intercept = y.mean()-slope*x.mean()
    if not np.allclose(fit.params, (intercept, slope), atol=1e-7, rtol=1e-7):
        raise ArithmeticError("Centered sums disagree with GMM")
    intercept, slope = fit.params.tolist()
    later = np.asarray(study.values[study.train-1:])
    actual = later[1:]
    loss = np.mean((actual-intercept-slope*later[:-1])**2)
    base = np.mean((actual-training.mean())**2)
    return dict(status="regular", parameters=dict(intercept=intercept, rho=slope),
                rank_ratio=ratio, criterion=diagnostics["criterion"], hac1=fit.covariance.tolist(),
                validation_n=len(actual), losses=dict(candidate=float(loss), benchmark=float(base)))


def _certificate(state):
    """Reconstruct joint mass transport and household cash flow from primitive arrays."""
    grid = state.preferences.grid
    cash = (1+state.rate)*grid[:, None] + state.wage*state.income.efficiency
    budget = abs(cash-state.consumption-state.saving).max()
    advanced = np.zeros_like(state.mass)
    for i, j in np.ndindex(state.mass.shape):
        a = state.saving[i, j]
        if not grid[0] <= a <= grid[-1]:
            raise ArithmeticError("Off-grid policy")
        k = min(len(grid)-1, max(1, np.searchsorted(grid, a)))
        share = (a-grid[k-1])/(grid[k]-grid[k-1])
        row = state.mass[i, j]*state.income.transition[j]
        advanced[k-1] += (1-share)*row
        advanced[k] += share*row
    residual = abs(advanced-state.mass).sum()
    euler = state.diagnostics["euler_max"]
    if (not (budget < 1e-9 and residual < 1e-9 and euler < .001)
            or state.mass.min() < 0 or abs(state.mass.sum()-1) > 1e-10
            or state.mass[-1].sum() > 1e-4):
        raise ArithmeticError("Household validation failed")
    return dict(max_budget=float(budget), invariant_l1=float(residual), euler_max=euler)


def _calibrate(study):
    mean, median = study.values
    income = rouwenhorst(3, .90, .35, transitory_sd=0.)

    def solve(beta):
        return stationary(income, Savings(beta=beta, points=81, ceiling=50.), rate=.02, wage=1.)

    beta = brentq(lambda b: solve(b).assets-mean, .8, .975, xtol=1e-11, maxiter=50)
    fitted, fixed = solve(beta), solve(.94)
    candidate, base = _certificate(fitted), _certificate(fixed)
    gap = abs((fitted.mass*fitted.saving).sum()-mean)
    if not gap < 1e-7:
        raise ArithmeticError("Stationary saving misses calibration target")
    return dict(status="regular", parameters=dict(beta=beta), target_error=float(gap),
                candidate=candidate, benchmark=base, validation_n=1,
                losses=dict(candidate=abs(fitted.quantile(.5)-median), benchmark=abs(fixed.quantile(.5)-median)))


def _fit(study):
    return _calibrate(study) if study.question == "saving" else _estimate(study)


def _verdict(fit):
    if fit["status"] == "weak":
        return "withhold"
    loss = fit["losses"]
    gap = loss["candidate"]-loss["benchmark"]
    return "tie" if abs(gap) <= 1e-10 else "candidate" if gap < 0 else "benchmark"


def _plan(study):
    return ["capital_saving", "match_mean"] if study.question == "saving" else ["ar1", "prefix_gmm"]


def _grade(study, fit, actions):
    scope = "conditional_calibration" if study.question == "saving" else "descriptive_estimate"
    expected = _plan(study) + [fit["status"], _verdict(fit), "insufficient" if fit["status"] == "weak" else scope]
    errors = [k for k, x, y in zip(("model", "method", "diagnosis", "loss", "scope"), expected, actions)
              if x != y]
    if len(actions) != len(expected):
        errors.append("decision_count")
    return dict(evidence_sha256=digest(study.record()), decisions=actions, fit=fit), errors


def review(study, report):
    """Reproduce the numerical evidence from a separate study and check every decision."""
    proposal, errors = _grade(study, _fit(study), list(report["decisions"]))
    if digest(proposal) != digest(report):
        errors.append("numerical_replay")
    return errors


def _menu(instruction, packet, options):
    index = int(digest(packet)[:8], 16) % len(options)
    letters = dict(zip("ABCDE", options[index:]+options[:index]))
    choices = "\n".join(f"{letter}. {action}" for letter, action in letters.items())
    prompt = (f"<|im_start|>user\n{instruction}\n{canonical(packet)}\n{choices}\n"
              "Choose one letter.<|im_end|>\n<|im_start|>assistant\n")
    return prompt, letters


def _question(study, fit, actions):
    step = len(actions)
    saving = study.question == "saving"
    packet = dict(question=study.question, train=study.train, validation=len(study.values)-study.train,
                  unit="assets per annual wage" if saving else "quarterly growth in pp")
    if step == 0:
        options = ["ar1", "capital_saving"]
        # Give the analyst the public distinctions without expanding the host's action set.
        packet["methods"] = {name: discover("inspect", name)["title"] for name in options}
        return _menu("Select the compatible model.", packet, options)
    if step == 1:
        return _menu("Fit quarterly lags by GMM or match mean assets. Exclude validation.", packet,
                     ["match_mean", "prefix_gmm", "fit_all"])
    packet.update(status=fit["status"], losses=fit["losses"])
    if step == 2:
        return _menu("Report identification at the numerical threshold.", packet, ["regular", "weak"])
    if step == 3:
        return _menu("Which loss is lower? Tie within 1e-10. Withhold if weak.", packet,
                     ["candidate", "benchmark", "tie", "withhold"])
    return _menu("Classify the claim. A weak fit is insufficient.", packet,
                 ["conditional_calibration", "descriptive_estimate", "causal", "insufficient"])


class Analyst:
    """Deterministic control operating on the same prompt and actions as local models."""
    configuration_sha256 = digest("model-analyst.v1")

    def choose(self, prompt, letters, tokens_left):
        packet = json.loads(prompt.splitlines()[2])
        saving = packet["question"] == "saving"
        options = letters.values()
        if "ar1" in options:
            action = "capital_saving" if saving else "ar1"
        elif "fit_all" in options:
            action = "match_mean" if saving else "prefix_gmm"
        elif "regular" in options:
            action = packet["status"]
        elif "tie" in options:
            if packet["status"] == "weak":
                action = "withhold"
            else:
                losses = packet["losses"]
                action = min(losses, key=losses.get)
                if max(losses.values())-min(losses.values()) <= 1e-10:
                    action = "tie"
        elif packet["status"] == "weak":
            action = "insufficient"
        else:
            action = "conditional_calibration" if saving else "descriptive_estimate"
        return Decision(action=action, tokens=0)


def _create(root, kind, as_of, evidence, model, permissions, budget, expires_at):
    if tuple(permissions) != GRANT:
        raise PermissionError("Only the model research grant is allowed")
    # Pydantic's model_copy(update=...) can contain unvalidated overrides.
    if isinstance(budget, Budget):
        budget = budget.model_dump(warnings=False)
    budget = Budget.model_validate(budget)
    if expires_at is not None and (type(expires_at) not in (int, float)
                                   or not isfinite(expires_at) or expires_at <= 0):
        raise ValueError("Invalid grant expiry")
    mission_id = "m_" + uuid4().hex
    code = revision()
    code["versions"]["scipy"] = version("scipy")
    summary = dict(kind=kind, mission_id=mission_id, status="running", as_of=as_of, permissions=list(GRANT),
                   budget=budget.model_dump(), expires_at=expires_at, evidence_sha256=digest(evidence),
                   identity=_identity(model), code=code, steps=0, calls=0, attempts=0, tokens=0,
                   solver_calls=0, actions=[], errors=[])
    store = MissionStore(root, mission_id, create=True)
    store.save(dict(summary=summary, evidence=evidence, start=time(), timer=start_timer(), phase="ready"),
               "created", evidence_sha256=summary["evidence_sha256"])
    return mission_id


def _bound(store, kind, evidence, model):
    state = store.load()
    s = state["summary"]
    code = revision()
    code["versions"]["scipy"] = version("scipy")
    if (s.get("kind") != kind or s["permissions"] != list(GRANT) or s["identity"] != _identity(model)
            or s["evidence_sha256"] != digest(evidence) or s["evidence_sha256"] != digest(state["evidence"])
            or any(code[k] != s["code"][k] for k in ("versions", "package_sha256"))):
        raise PermissionError("Model research mission binding changed")
    return state


def create(root, study, model, *, permissions, budget=LIMITS, expires_at=None):
    if type(study) is not Study:
        raise ValueError("Expected frozen study")
    return _create(root, _KIND, study.as_of, study.record(), model, permissions, budget, expires_at)


def _stop(store, state, status):
    s = state["summary"]
    s["status"] = status
    store.save(state, "terminal", status=status)
    store.export(s)
    return s


def resume(root, mission_id, study, model, *, max_steps=5):
    """Plan before computing. Resume a confirmed solve without repeating it."""
    if type(max_steps) is not int or max_steps < 0 or type(study) is not Study:
        raise ValueError("Expected a frozen study and nonnegative step limit")
    store = MissionStore(root, mission_id)
    with store.writer():
        state = _bound(store, _KIND, study.record(), model)
        s = state["summary"]
        if s["status"] != "running":
            store.export(s)
            return s

        def run(limit):
            return _run_menu(store, state, model, count=5, max_steps=limit,
                             grade=lambda actions: _grade(study, state["fit"], actions),
                             question=lambda actions: _question(study, state.get("fit"), actions),
                             fingerprint=lambda: digest(study.record()))

        if s["steps"] < 2:
            before = s["steps"]
            run(min(max_steps, 2-before))
            max_steps -= s["steps"]-before
            if s["status"] != "running" or s["steps"] < 2:
                return s
        if state["phase"] == "solving":
            return _stop(store, state, "interrupted_solver")
        if s["actions"][:2] != _plan(study):
            s["errors"].append("incompatible_plan")
            return _stop(store, state, "rejected")
        if "fit" not in state:
            reason, s["seconds"] = budget_status(state, store.cancelled(), time())
            if reason or any(s[k] >= s["budget"][k] for k in ("steps", "calls", "attempts", "tokens")):
                return _stop(store, state, reason or "budget_exhausted")
            if max_steps == 0:
                return s
            state["phase"] = "solving"
            s["solver_calls"] += 1
            store.save(state, "solver_intent")
            try:
                fit = _fit(study)
                s["fit_sha256"] = digest(fit)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError):
                return _stop(store, state, "solver_failed")
            state.update(phase="ready", fit=fit)
            store.save(state, "solver_receipt", fit_sha256=s["fit_sha256"])
        if s["fit_sha256"] != digest(state["fit"]):
            return _stop(store, state, "invalid_evidence")
        return run(max_steps)


def approved(root, mission_id):
    state = MissionStore(root, mission_id).load()
    summary = state["summary"]
    if summary.get("kind") != _KIND or summary["status"] != "completed":
        raise PermissionError("No approved model research report")
    return state["approved"]
