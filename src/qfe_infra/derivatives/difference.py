"""European finite differences in normalized forward coordinates."""

from math import isfinite, log, sqrt

import numpy as np

from ..numeric import finite_real as _real
from ..stochastic import GBM, diffusion_generator
from .european import EuropeanOption, _discounted_strike


def _advance(values, generator, dt, steps):
    """Two Rannacher startup intervals then Crank–Nicolson with fixed Dirichlet data."""
    try:
        from scipy.linalg import solve_banded
    except ImportError:
        raise RuntimeError('Install the pricing extra: pip install -e ".[pricing]"') from None

    # Four backward Euler half steps use the same LHS as full Crank–Nicolson steps.
    half = .5 * dt
    lower, upper = generator.lower, generator.upper
    lhs = np.zeros((3, len(lower)))
    lhs[0, 1:] = -half * upper[:-1]
    lhs[1] = 1 - half * generator.diagonal
    lhs[2, :-1] = -half * lower[1:]
    for i in range(steps + 2):
        rhs = values[1:-1].copy()
        if i >= 4:
            rhs += half * generator.apply(values)
        rhs[0] += half * lower[0] * values[0]
        rhs[-1] += half * upper[-1] * values[-1]
        values[1:-1] = solve_banded((1, 1), lhs, rhs)


def finite_difference(model: GBM, option: EuropeanOption, *, space_steps=400,
                      time_steps=128, log_width=None) -> float:
    """Solve the transformed Q pricing PDE on an even number of log-forward intervals."""
    if type(space_steps) is not int or space_steps < 4 or space_steps % 2:
        raise ValueError("Expected an even number of at least four space steps")
    if type(time_steps) is not int or time_steps < 2:
        raise ValueError("Expected at least two time steps")
    if log_width is not None:
        log_width = _real(log_width, "log width")
        if log_width <= 0:
            raise ValueError("Expected positive log width")
    pv = _discounted_strike(model, option)
    if option.maturity == 0 or model.volatility == 0:
        return max(option.sign * (model.spot - pv), 0.)

    # V = K exp(-r tau) u(y,tau), y = S exp(r tau) / K.
    # u_tau = sigma² y² u_yy / 2, so constants and linear forwards are preserved.
    y = model.spot / pv
    if not 0 < y < float("inf"):
        raise FloatingPointError("Unrepresentable normalized forward")
    if log_width is None:
        vol = model.volatility * sqrt(option.maturity)
        log_width = abs(log(y)) + 8 * vol + .5 * vol**2
    if abs(log(y)) >= log_width:
        raise ValueError("Normalized forward must be strictly inside the spatial grid")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        grid = np.exp(np.linspace(-log_width, log_width, space_steps + 1))
        grid[space_steps // 2] = 1.
        generator = diffusion_generator(grid, drift=0., diffusion=model.volatility * grid[1:-1])
        values = np.maximum(option.sign * (grid - 1), 0.)
        _advance(values, generator, option.maturity / time_steps, time_steps)
        result = pv * float(np.interp(y, grid, values))
    if not isfinite(result) or result < 0:
        raise FloatingPointError("Invalid PDE value, check domain and refine the grid")
    return result
