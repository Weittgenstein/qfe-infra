"""CE28. Transfer quarterly household targets and audit path dependence."""
from dataclasses import asdict, dataclass, fields, replace
from itertools import combinations
from math import comb, fsum

import numpy as np

from ..datasets.models import instant
from . import editions
from .distributional import Rules, _resources, hank_steady, nonlinear
from .heterogeneous import Savings, _array, _finite, _fixed_point, rouwenhorst
from .policy_experiment import check_policy


def decompose(groups, evaluate):
    """Exact order effects for a scalar counterfactual, one solve per subset.

    evaluate(frozenset) receives the groups switched from base to alternative.
    For n groups, a predecessor set of size k occurs in a fraction
    1 / (n * choose(n-1, k)) of permutations for the given group.
    """
    if isinstance(groups, (str, set, frozenset)):
        raise ValueError("Use an ordered sequence of group names")
    names = tuple(groups)
    n = len(names)
    if (not 1 <= n <= 8 or any(not isinstance(k, str) or not k.strip() for k in names)
            or len(set(names)) != n):
        raise ValueError("Use one to eight distinct group names")
    values = {}
    for size in range(n+1):
        for subset in combinations(names, size):
            selected = frozenset(subset)
            value = evaluate(selected)
            _finite(value)
            values[selected] = float(value)

    def sequential(order):
        result = {}
        before = frozenset()
        for name in order:
            after = before | {name}
            result[name] = values[after] - values[before]
            before = after
        return result

    base, end = values[frozenset()], values[frozenset(names)]
    forward, reverse = sequential(names), sequential(reversed(names))
    average, ranges, alone = {}, {}, {}
    for name in names:
        effects = [(len(s), values[s | {name}] - v) for s, v in values.items() if name not in s]
        average[name] = fsum(delta/(n*comb(n-1, k)) for k, delta in effects)
        changes = [delta for _, delta in effects]
        ranges[name] = [min(changes), max(changes)]
        alone[name] = values[frozenset({name})] - base
    joint = end - base
    _finite(joint, *forward.values(), *reverse.values(), *average.values())
    residual = max(abs(fsum(row.values()) - joint) for row in (forward, reverse, average))
    if residual > 1e-12 * max(1., abs(joint)):
        raise ArithmeticError("Order contributions do not reconcile with joint change")
    return dict(order=names, baseline=base, counterfactual=end, joint=joint,
                standalone=alone, interaction=joint-fsum(alone.values()), forward=forward,
                reverse=reverse, shapley=average, ranges=ranges, residual=residual)


@dataclass(frozen=True)
class Change:
    """A project input. Jointly determined inputs may share an attribution group."""
    value: float
    kind: str
    group: str
    source: str
    mapping: str
    available_at: str

    def __post_init__(self):
        _finite(self.value)
        if (self.kind not in ("measured", "estimated", "calibrated", "assumed", "theory")
                or any(not isinstance(v, str) or not v.strip() for v in
                       (self.source, self.group, self.mapping))):
            raise ValueError("Document the group, source and mapping of each change")
        object.__setattr__(self, "available_at", instant(self.available_at).isoformat())


def balance_targets(frame, *, wave, source, available_at):
    """Two stock targets from a single weighted cross section in common units.

    Each row represents a distinct household within its wave. Imputation,
    sampling uncertainty and mappings to liquid and locked claims are upstream.
    No cross-wave identities or transition estimates are constructed.
    """
    columns = {"wave", "household", "weight", "annual_income", "liquid", "locked"}
    if not frame.columns.is_unique or columns - set(frame.columns) or frame["wave"].isna().any():
        raise ValueError("Expected complete survey keys and named columns")
    part = frame.loc[frame["wave"] == wave]
    ids = part["household"]
    if part.empty or ids.isna().any() or not ids.is_unique:
        raise ValueError("Expected one observation per household in the selected wave")
    weights, income, liquid, locked = (
        _array(part[k]) for k in ("weight", "annual_income", "liquid", "locked"))
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Specify a source")
    total = weights @ income
    if (min(weights) <= 0 or min(liquid) < 0 or not (weights @ liquid > 0) or min(locked) < 0
            or not np.isfinite(total) or total <= 0):
        raise ValueError("Invalid balances, income or weights")
    result = {}
    for name, label, assets in [("debt", "liquid", liquid), ("pension", "locked", locked)]:
        mapping = f"Wave {wave}, {len(ids)} households. Four times weighted {label} / annual income"
        result[name] = Change(4*(weights @ assets)/total, "calibrated", name,
                              source, mapping, available_at)
    return result


# A rule's annual real rate enters through a single conversion. CE24 clears
# beta endogenously. Grid settings remain common across all coalitions.
_RULES = {f.name for f in fields(Rules)} - {"rate"}
_INPUTS = _RULES | {"annual_real_rate", "annual_persistence", "log_sd", "gamma", "floor"}


def _solve(parent, overrides):
    p = parent.parameters
    inputs = {**p, **p["rules"], **overrides}
    annual, rho = inputs["annual_real_rate"], inputs["annual_persistence"]
    _finite(annual, rho)
    if annual <= -1 or not 0 < rho < 1:
        raise ValueError("Invalid annual real rate or income persistence")
    rules = Rules(rate=(1+annual)**.25-1, **{k: inputs[k] for k in _RULES})
    labor = rouwenhorst(p["income_states"], rho**.25, inputs["log_sd"], transitory_sd=0.)
    pref = Savings(**{f.name: inputs[f.name] for f in fields(Savings)})
    return hank_steady(labor, rules, preferences=pref, pension_nodes=p["pension_nodes"])


def _fixed_beta(state, beta):
    """Stationary household block at inherited patience, before imposing clearing."""
    r = state.rules
    pref = replace(state.preferences, beta=beta)
    cash = _resources(pref.grid, state.efficiency, state.pension_grid, r, 1+r.rate, 1., r.spending)
    c, _, mass, _ = _fixed_point(pref, r.rate, cash, state.transition, 10_000)
    asset_gap = float(pref.grid @ mass.sum(axis=1) - r.debt)
    goods_gap = float(np.sum(c*mass) + r.spending - 1)
    # A stationary household sector saves its inherited assets in aggregate.
    # Extra interest on excess assets then accounts for the entire goods gap.
    if abs(goods_gap - r.rate*asset_gap) > 1e-8 or mass[-1].sum() > 1e-5:
        raise ArithmeticError("Fixed-beta budget or liquid grid failed")
    return dict(beta=beta, excess_assets=asset_gap, excess_goods=goods_gap)


def transfer_hank(parent, changes, monetary, *, digest, as_of, name, country, sample, version):
    """Reclear each coalition and return a user-owned L3 edition.

    Compare impact consumption changes in steady quarterly output units
    under a common log innovation sequence. The fixed-beta diagnostic uses
    the destination institutions and receives no equilibrium interpretation.
    """
    parent.check(as_of=as_of, digest=digest, unit="quarterly goods and log shocks")
    p = parent.parameters
    if not (parent.name == "us_hank" or (parent.level == 3
            and p.get("model_family") == "distributional_hank" and p.get("period") == "quarter")):
        raise ValueError("Expected a CE25 US HANK or compatible project edition")
    keys = {"rules", "annual_real_rate", "annual_persistence", "log_sd", "income_states",
            "pension_nodes", *(f.name for f in fields(Savings))}
    if (keys - set(p) or not isinstance(p["rules"], dict)
            or set(p["rules"]) != _RULES | {"rate"}):
        raise ValueError("Incomplete parent calibration")
    _finite(p["rules"]["rate"])
    if not changes or set(changes) - _INPUTS or not all(isinstance(v, Change) for v in changes.values()):
        raise ValueError("Specify supported economic inputs with provenance. Beta must clear")
    cutoff = max(instant(parent.available_at), *(instant(c.available_at) for c in changes.values()))
    if cutoff > instant(as_of):
        raise ValueError("Future calibration information")
    m = _array(monetary)
    if m.ndim != 1 or not len(m) or not m.any():
        raise ValueError("Expected a nonzero quarterly rule experiment")
    order = tuple(dict.fromkeys(c.group for c in changes.values()))
    outcomes = []
    destination = None

    def equilibrium(groups):
        nonlocal destination
        selected = {k: c.value for k, c in changes.items() if c.group in groups}
        state = _solve(parent, selected)
        if not groups and (abs(state.preferences.beta - p["beta"]) > 1e-8
                           or abs(state.rules.rate - p["rules"]["rate"]) > 1e-12):
            raise ValueError("Parent equilibrium does not reproduce")
        path = nonlinear(state, m)
        check_policy(state, path, m)
        response = float(path.consumption[0] - (1-state.rules.spending))
        outcomes.append(dict(groups=sorted(groups), beta=state.preferences.beta, impact=response,
                             clearing=state.diagnostics["clearing"], nonlinear=path.diagnostics))
        if len(groups) == len(order):
            destination = state
        return response

    effects = decompose(order, equilibrium)
    fixed = _fixed_beta(destination, p["beta"])
    origins = {k: dict(kind="inherited", source=digest) for k in sorted(_INPUTS)}
    origins.update({k: asdict(c) for k, c in changes.items()})
    origins["beta"] = dict(kind="equilibrium", mapping="Liquid demand equals debt")
    origins["rate"] = dict(kind="derived", mapping="Fourth root of annual gross minus one")
    for k in ("points", "ceiling", "income_states", "pension_nodes"):
        origins[k] = dict(kind="inherited", source=digest)
    params = dict(model_family="distributional_hank", period="quarter",
                  rules=asdict(destination.rules), periods=len(m), origins=origins,
                  **asdict(destination.preferences))
    for k in ("annual_real_rate", "annual_persistence", "log_sd", "income_states", "pension_nodes"):
        params[k] = changes[k].value if k in changes else p[k]
    return editions.project(
        name=name, version=version, country=country, sample=sample,
        method="CE24 steady-state refit and conditional impact consumption attribution",
        unit=parent.unit, cutoff=cutoff, available_at=as_of, parameters=params,
        sources=dict(parent=digest, parent_country=parent.country, parent_sample=parent.sample,
                     parent_limitations=parent.limitations),
        diagnostics=dict(steady=destination.diagnostics, fixed_beta=fixed),
        validation=dict(joint_residual=effects["residual"], parent_beta=outcomes[0]["beta"]),
        limitations="Inherited assumptions remain conditional. No causal or longitudinal identification.",
        results=dict(monetary=m, coalitions=outcomes, attribution=effects))
