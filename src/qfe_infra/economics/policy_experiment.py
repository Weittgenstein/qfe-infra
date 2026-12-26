"""CE27. Invert a CE24 policy experiment and follow household consumption.

Monetary news enters the rule in quarterly log units. The target is a change
in the posted nominal yield, with an explicit quotation convention.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .distributional import Transition, nonlinear
from .heterogeneous import _advance, _array, _count, _finite, _lottery


def rate_change_bp(state, path, *, convention):
    """Change from the stationary nominal rate. Annual quotes hold one yield fixed."""
    gross = _array(path.nominal)
    if np.any(gross <= 0):
        raise ValueError("Nonpositive gross nominal rate")
    baseline = 1 + state.rules.rate
    if convention == "quarterly":
        return 10_000 * (gross - baseline)
    if convention == "annual_simple":
        return 40_000 * (gross - baseline)
    if convention == "annual_effective":
        return 10_000 * (gross**4 - baseline**4)
    raise ValueError("Specify quarterly, annual_simple or annual_effective")


def check_policy(state, path, monetary):
    """Check inflation, posted returns and resource clearing from levels.

    Use the discounted sum in the Phillips curve, then the policy rule.
    This tests the price equations independently of the solver's recursion.
    It does not certify household optimality or uniqueness of equilibrium.
    """
    m, y = _array(monetary), _array(path.output)
    if (y.ndim != 1 or not len(y) or y.min() <= 0
            or any(_array(x).shape != y.shape for x in
                   (m, path.inflation, path.nominal, path.consumption, path.spending))):
        raise ValueError("Invalid policy path or incompatible horizons")
    r = state.rules
    log_y = np.log(y)
    discounts = r.price_discount**np.arange(len(y))
    pi = r.slope * np.array([discounts[:len(y)-t] @ log_y[t:] for t in range(len(y))])
    posted = (1 + r.rate) * np.exp(r.phi_pi*pi + r.phi_y*log_y + m)
    errors = {
        "inflation": float(np.max(abs(path.inflation - pi))),
        "nominal": float(np.max(abs(path.nominal - posted))),
        "goods": float(np.max(abs(path.consumption + path.spending - y))),
    }
    if not np.isfinite(posted).all() or max(errors.values()) > 1e-8:
        raise ArithmeticError(f"Policy or resource identity failed: {errors}")
    return errors


@dataclass(frozen=True)
class RateExperiment:
    """A conditional root on the specified branch, with the full equilibrium path."""
    target_bp: float
    period: int
    convention: str
    tolerance_bp: float
    bracket: tuple[float, float]
    shape: np.ndarray
    amplitude: float
    monetary: np.ndarray
    achieved_bp: float
    evaluations: int
    checks: dict
    path: Transition

    @property
    def residual_bp(self):
        return self.achieved_bp - self.target_bp


def target_rate(state, shape, *, target_bp, period, convention, bracket,
                tolerance_bp=1e-6, probes=5):
    """Find a quarterly log-rule amplitude for a realized nominal yield change.

    The shock is amplitude * shape. Dates start at zero. The caller chooses
    the branch in amplitude units. A monotone probe screen detects obvious
    ambiguity but cannot prove monotonicity between probes.
    """
    impulse = _array(shape)
    lo, hi = bracket
    _finite(lo, hi, target_bp, tolerance_bp)
    _count(period, 0)
    _count(probes, 3)
    if (impulse.ndim != 1 or period >= impulse.size or not impulse.any()
            or lo >= hi or tolerance_bp <= 0):
        raise ValueError("Invalid impulse, target period, bracket or tolerance")
    values = {}

    def response(a):
        if a not in values:
            path = nonlinear(state, a * impulse)
            values[a] = float(rate_change_bp(state, path, convention=convention)[period])
        return values[a]

    samples = np.array([response(a) for a in np.linspace(lo, hi, probes)])
    slope = np.diff(samples)
    if not np.isfinite(samples).all() or not (np.all(slope > 0) or np.all(slope < 0)):
        raise ValueError("Ambiguous response on this branch. Supply a narrower bracket")
    if not samples.min() <= target_bp <= samples.max():
        raise ValueError(f"Target outside branch range [{samples.min()}, {samples.max()}] bp")
    amplitude = brentq(lambda a: response(a) - target_bp, lo, hi, xtol=1e-14)
    # Re-solve in levels. A small amplitude error alone gives no rate guarantee.
    monetary = _array(amplitude * impulse)
    path = nonlinear(state, monetary)
    checks = check_policy(state, path, monetary)
    achieved = float(rate_change_bp(state, path, convention=convention)[period])
    if not np.isfinite(achieved) or abs(achieved - target_bp) > tolerance_bp:
        raise ArithmeticError(f"Realized change {achieved} bp missed target {target_bp} bp")
    return RateExperiment(target_bp, period, convention, tolerance_bp, (lo, hi),
                          impulse, amplitude, monetary, achieved, len(values)+1, checks, path)


def _split(mass, wealth, edges):
    """Allocate each wealth atom proportionally where a quantile cuts a tie."""
    _, index = np.unique(wealth.ravel(), return_inverse=True)
    atoms = np.bincount(index, weights=mass.ravel())
    right = np.cumsum(atoms)
    left = right - atoms
    for low, high in zip(edges[:-1], edges[1:]):
        overlap = np.maximum(0., np.minimum(right, high) - np.maximum(left, low))
        fractions = np.divide(overlap, atoms, out=np.zeros_like(atoms), where=atoms > 0)
        yield mass * fractions[index].reshape(mass.shape)


@dataclass(frozen=True)
class GroupConsumption:
    """Rows are quarters. Columns are groups ordered by beginning balances."""
    rank: str
    grouping: str
    weights: np.ndarray
    baseline: np.ndarray
    scenario: np.ndarray

    @property
    def change(self):
        """Per capita consumption change in steady quarterly output units."""
        return self.scenario - self.baseline


def group_consumption(state, path, *, rank="wealth", grouping="initial",
                      quantiles=(0., .2, .4, .6, .8, 1.)):
    """Compare initial cohorts or contemporaneous ranks to the same no-news design.

    Wealth adds liquid and locked assets at par. Liquid ranks use only the
    first. Each ranking sorts on one scalar and cannot condition on a second
    asset. Ties share group membership proportionally. Under initial
    assignment, carry group mass forward under each
    policy separately, including in the stationary counterfactual.
    """
    edges = _array(quantiles)
    if (edges.ndim != 1 or edges.size < 2 or edges[0] != 0 or edges[-1] != 1
            or np.any(np.diff(edges) <= 0)):
        raise ValueError("Expected increasing quantiles spanning [0, 1]")
    if rank not in ("wealth", "liquid") or grouping not in ("initial", "current"):
        raise ValueError("Unknown rank or grouping")
    grid = state.preferences.grid
    wealth = grid[:, None] + (state.pension_grid if rank == "wealth" else 0.)
    wealth = np.broadcast_to(wealth, state.mass.shape)
    n = len(path.output)
    if (not n or path.mass.shape != (n+1, *state.mass.shape)
            or path.saving.shape != (n, *state.mass.shape)
            or not np.allclose(path.mass[0], state.mass, rtol=0., atol=1e-12)):
        raise ValueError("Path has different grids or initial distribution")
    weights = np.diff(edges)

    def levels(scenario):
        r = state.rules
        groups = list(_split(state.mass, wealth, edges))
        rows = []
        for t in range(n):
            if scenario:
                expected = path.mass[t]
                saving = path.saving[t]
                # Reconstruct consumption from the household budget, not an
                # allocation of aggregate consumption proportional to wealth.
                net = path.output[t] - path.tax[t] - r.payout*r.pension
                c = (path.gross_real[t]*grid[:, None] + net*state.efficiency
                     + (r.payout+r.rate)*state.pension_grid - saving)
            else:
                expected, saving, c = state.mass, state.saving, state.consumption
            if grouping == "current":
                groups = list(_split(expected, wealth, edges))
            if (np.any(c <= 0) or not np.isfinite(c).all()
                    or not np.allclose(np.sum(groups, axis=0), expected, rtol=0., atol=1e-10)
                    or not np.allclose(np.sum(groups, axis=(1, 2)), weights, rtol=0., atol=1e-10)):
                raise ArithmeticError("Household budgets or group masses failed")
            rows.append([np.sum(g*c) for g in groups])
            if grouping == "initial" and t+1 < n:
                low, prob = _lottery(grid, saving)
                groups = [_advance(g, low, prob, state.transition) for g in groups]
        total = path.consumption if scenario else 1 - r.spending
        if not np.allclose(np.sum(rows, axis=1), total, rtol=0., atol=1e-8):
            raise ArithmeticError("Group consumption does not reconcile")
        return np.asarray(rows) / weights

    return GroupConsumption(rank, grouping, weights, levels(False), levels(True))
