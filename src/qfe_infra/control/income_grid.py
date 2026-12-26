"""A wealth-grid alternative to the finite income tree for longer horizons."""
from dataclasses import dataclass

import numpy as np

from ..numeric import finite_array as _array, finite_real as _real
from .preferences import positive


@dataclass(frozen=True)
class GridPolicy:
    grids: tuple[np.ndarray, ...]
    weights: tuple[np.ndarray, ...]
    terminal_probabilities: np.ndarray
    expected_utility: float
    mean_shortfall: float


def income_grid(risky_gross, *, safe_gross, wealth, income, income_risk, correlation,
                liability, gamma, floor, max_weight=1., nodes=501):
    """Backward CRRA control with interpolation and conservative forward transport.

    Match solve_income's binary innovations and tangent extension. Expected
    utility uses surplus measured in units of initial wealth.
    """
    safe = positive(safe_gross, "safe gross")
    initial = positive(wealth, "wealth")
    gamma = positive(gamma, "risk aversion")
    threshold = positive(floor, "utility floor") / initial
    debt = _real(liability, "liability")
    risk = _real(income_risk, "income risk")
    corr = _real(correlation, "correlation")
    cap = _real(max_weight, "weight cap")
    returns = _array(risky_gross, "risky returns")
    wages = _array(income, "income")
    if (returns.shape != (2,) or not 0 < returns[0] < returns[1] or debt < 0
            or not 0 <= risk <= 1 or abs(corr) > 1 or not 0 <= cap <= 1 or abs(gamma-1) <= 1e-9
            or wages.ndim != 1 or not len(wages) or (wages < 0).any()
            or type(nodes) is not int or nodes < 3):
        raise ValueError("Invalid income grid")
    prob = (1 + corr*np.array([1., -1., -1., 1.])) / 4
    excess = returns.repeat(2) - safe
    multipliers = 1 + risk*np.array([-1., 1., -1., 1.])
    # Reachable upper bounds at each date. Normalize internally and include
    # the liability and utility kink exactly in the terminal grid.
    grids = [np.ones(1)]
    for wage in wages:
        high = grids[-1][-1]*(safe+cap*max(excess[-1], 0.)) + wage/initial*(1+risk)
        if not np.isfinite(high) or high <= 0:
            raise ArithmeticError("Invalid reachable domain")
        grids.append(np.linspace(0., high, nodes))
    for point in (debt/initial, debt/initial+threshold):
        if 0 < point < high and np.min(np.abs(grids[-1]-point)) > 1e-12*high:
            grids[-1] = np.sort(np.append(grids[-1], point))

    def children(t, w):
        growth = safe + w[:, None] * excess
        return grids[t][:, None]*growth + wages[t]/initial*multipliers

    net = grids[-1] - debt/initial
    base = np.maximum(net, threshold)
    terminal = base**(1-gamma)/(1-gamma) + base**(-gamma)*(net-base)
    values, policy = terminal, []
    for t in reversed(range(len(wages))):
        grid = grids[t+1]
        slopes = np.diff(values) / np.diff(grid)
        # The concave interpolant has a monotone one-sided derivative along
        # each action line. A bisection can locate a boundary or a kink.
        lo, hi = np.zeros(len(grids[t])), np.full(len(grids[t]), cap)
        for _ in range(36):
            mid = (lo+hi)/2
            points = children(t, mid)
            lower = np.clip(np.searchsorted(grid, points)-1, 0, len(grid)-2)
            positive_gain = (slopes[lower] @ (excess*prob) > 0) & (grids[t] > 0)
            lo = np.where(positive_gain, mid, lo)
            hi = np.where(positive_gain, hi, mid)
        policy.append(lo)
        values = np.interp(children(t, lo), grid, values) @ prob
    policy.reverse()

    mass = np.ones(1)
    for t, w in enumerate(policy):
        grid = grids[t+1]
        points = children(t, w)
        lower = np.clip(np.searchsorted(grid, points)-1, 0, len(grid)-2)
        share = (points-grid[lower])/(grid[lower+1]-grid[lower])
        if share.min() < -1e-8 or share.max() > 1+1e-8:
            raise ArithmeticError("Wealth outside grid")
        share = share.clip(0., 1.)
        flow = mass[:, None] * prob
        mass = np.zeros(len(grid))
        np.add.at(mass, lower, flow*(1-share))
        np.add.at(mass, lower+1, flow*share)
        if abs(mass.sum()-1) > 1e-10 or not np.isclose(mass @ grid, np.sum(points*flow), rtol=1e-11):
            raise ArithmeticError("Grid transport lost mass or wealth")
    if not np.isfinite(values[0]) or not np.isclose(mass @ terminal, values[0], rtol=1e-10):
        raise ArithmeticError("Forward and backward welfare disagree")
    return GridPolicy(tuple(initial*x for x in grids), tuple(policy), mass, float(values[0]),
                      float(initial*(mass @ np.maximum(-net, 0.))))
