"""Implicit time stepping and policy iteration on a log-wealth grid."""
from dataclasses import dataclass

import numpy as np

from ..stochastic import diffusion_generator
from .market import Market
from .preferences import Preferences, positive


@dataclass(frozen=True)
class HJBResult:
    """Values include the two boundary nodes. Controls live at interior nodes."""
    wealth: np.ndarray
    remaining: np.ndarray
    values: np.ndarray
    consumption: np.ndarray
    weights: np.ndarray
    residuals: np.ndarray
    iterations: np.ndarray


def solve_hjb(market: Market, preferences: Preferences, *, horizon: float, wealth_bounds,
              nodes: int, steps: int, tolerance=1e-9, max_iterations=30) -> HJBResult:
    """Homogeneous unconstrained HJB. Refuse a nonmonotone centered stencil."""
    from scipy.linalg import solve_banded

    horizon = positive(horizon, "horizon")
    tolerance = positive(tolerance, "tolerance")
    lo, hi = (positive(x, "wealth bound") for x in wealth_bounds)
    if (lo >= hi or type(nodes) is not int or nodes < 5 or type(steps) is not int or steps < 1
            or type(max_iterations) is not int or max_iterations < 1):
        raise ValueError("Invalid HJB grid or iteration budget")
    x = np.linspace(np.log(lo), np.log(hi), nodes)
    h, dt = x[1] - x[0], horizon / steps
    wealth = np.exp(x)
    w = wealth[1:-1]
    q, p = preferences.q, preferences.p
    left, right = np.exp([-q*h, q*h])
    excess = np.asarray(market.drift) - market.rate
    direction = np.linalg.solve(market.covariance, excess)
    sharpe2 = excess @ direction

    def maximize(v):
        vx = (v[2:] - v[:-2]) / (2*h)
        curvature = vx - np.diff(v, n=2) / h**2
        if (vx <= 0).any() or (curvature <= 0).any() or (q*v <= 0).any():
            raise ArithmeticError("Lost monotonicity, concavity or utility domain")
        scale = vx / curvature
        c = ((q*v[1:-1])**(1-p/q) * w / vx) ** preferences.elasticity
        variance = scale**2 * sharpe2
        drift = market.rate + scale * sharpe2 - c/w - variance/2
        generator = diffusion_generator(x, drift=drift, diffusion=np.sqrt(variance))
        f, fv = preferences.aggregator(c, v[1:-1])
        return c, scale[:, None] * direction, generator, f, fv

    values = np.empty((steps+1, nodes))
    values[0] = (preferences.bequest * wealth)**q / q
    consumption = np.empty((steps+1, nodes-2))
    weights = np.empty((*consumption.shape, len(excess)))
    residuals = np.zeros(steps+1)
    iterations = np.zeros(steps+1, dtype=int)
    consumption[0], weights[0], *_ = maximize(values[0])
    for k in range(1, steps+1):
        v = values[k]
        v[:] = values[k-1]
        for it in range(max_iterations+1):
            c, pi, gen, f, fv = maximize(v)
            error = (v[1:-1] - values[k-1, 1:-1]) / dt - gen.apply(v) - f
            norm = np.max(np.abs(error / v[1:-1]))
            if norm <= tolerance:
                consumption[k], weights[k] = c, pi
                residuals[k], iterations[k] = norm, it
                break
            if it == max_iterations:
                raise ArithmeticError("HJB iteration budget exhausted")
            # Envelope derivative at the maximizing controls. Eliminate the
            # homogeneous ghost values in the first and last interior rows.
            bands = np.zeros((3, nodes-2))
            bands[0, 1:] = -gen.upper[:-1]
            bands[1] = 1/dt - gen.diagonal - fv
            bands[1, 0] -= left * gen.lower[0]
            bands[1, -1] -= right * gen.upper[-1]
            bands[2, :-1] = -gen.lower[1:]
            v[1:-1] -= solve_banded((1, 1), bands, error)
            v[0], v[-1] = left*v[1], right*v[-2]
    return HJBResult(wealth, np.linspace(0, horizon, steps+1), values, consumption,
                     weights, residuals, iterations)
