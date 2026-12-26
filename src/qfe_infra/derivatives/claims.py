"""Exercise policies, monitored averages and discrete hedging under constant rates."""
from dataclasses import dataclass, replace
from math import exp, expm1, fsum, isfinite, sqrt

import numpy as np

from ..numeric import finite_array as _array, finite_real as _real
from ..stochastic import GBM, _grid, brownian_increments
from .european import Estimate, EuropeanOption, _estimate, black_scholes
from .surface import greeks


def exercise_tree(model: GBM, option: EuropeanOption, *, steps: int, american=True):
    """CRR lattice with optional exercise on every node including time zero."""
    if type(steps) is not int or steps < 1 or type(american) is not bool:
        raise ValueError("Expected positive integer steps and an exercise flag")
    t, r = option.maturity, model.rate
    if t == 0 or model.volatility == 0:
        value = black_scholes(model, option)
        return max(value, float(option.payoff(model.spot))) if american else value
    dt = t / steps
    h = model.volatility * sqrt(dt)
    p = expm1(r * dt + h) / expm1(2 * h)
    if not 0 < p < 1:
        raise ValueError("Non-interior Q probability, increase the step count")
    df = exp(-r * dt)
    index = np.arange(steps + 1)
    with np.errstate(over="raise", invalid="raise", under="raise"):
        def intrinsic(n):
            return option.payoff(model.spot * np.exp(h * (2 * index[:n+1] - n)))

        v = intrinsic(steps)
        for n in reversed(range(steps)):
            v = df * ((1 - p) * v[:-1] + p * v[1:])
            if american:
                v = np.maximum(v, intrinsic(n))
    return float(v[0])


def _fixings(option, times):
    grid = _grid(times)
    if grid[-1] != option.maturity:
        raise ValueError("Final fixing must equal maturity")
    return grid


def geometric_average(model: GBM, option: EuropeanOption, *, times):
    """Equally weighted geometric Asian, first fixing after time zero."""
    grid = _fixings(option, times)
    n = len(grid) - 1
    variance = model.volatility**2 * (np.diff(grid) @ (np.arange(n, 0, -1) / n)**2)
    t = option.maturity
    prepaid = model.spot * exp(model.log_drift * grid[1:].mean() + .5 * variance - model.rate * t)
    return black_scholes(replace(model, spot=prepaid, volatility=sqrt(variance / t)), option)


def arithmetic_average(model: GBM, option: EuropeanOption, *, times, paths, seed,
                       control=True) -> Estimate:
    """Fixed-strike arithmetic Asian. Use a unit geometric control, fixed before sampling."""
    grid = _fixings(option, times)
    if type(paths) is not int or paths < 2 or type(control) is not bool:
        raise ValueError("Expected at least two paths and a control flag")
    df = exp(-model.rate * option.maturity)
    dw = brownian_increments(grid, paths=paths, seed=seed)
    s = model.paths(grid, dw[:, :, 0])[:, 1:]
    discounted = df * option.payoff(s.mean(axis=1))
    count = int(np.count_nonzero(discounted))
    if control:
        known = geometric_average(model, option, times=grid)
        if s.shape[1] == 1:
            return Estimate(known, 0., (known, known), paths, seed, count)
        discounted += known - df * option.payoff(np.exp(np.mean(np.log(s), axis=1)))
    if model.volatility == 0:
        value = float(discounted[0])
        return Estimate(value, 0., (value, value), paths, seed, count)
    return _estimate(discounted, seed, count=count, expected=paths)


@dataclass(frozen=True)
class Hedge:
    time: float
    spot: float
    position: float
    bank: float
    fee: float
    settlement: float


def delta_hedge(model: GBM, option: EuropeanOption, *, times, spots, fee_bps=0.):
    """Short one cash-settled option. Finance stock trades and fees in the bank."""
    grid = _fixings(option, times)
    levels = _array(spots, "spot path")
    fee_bps = _real(fee_bps, "fee")
    if levels.shape != grid.shape or min(levels) <= 0 or levels[0] != model.spot or fee_bps < 0:
        raise ValueError("Expected aligned positive spots from inception and a nonnegative fee")
    bank, shares, previous = black_scholes(model, option), 0., 0.
    records = []
    for time, price in zip(grid, levels, strict=True):
        settlement = 0.
        if time < option.maturity:
            target = greeks(replace(model, spot=price),
                            replace(option, maturity=option.maturity-time)).delta
        else:
            target, settlement = 0., float(option.payoff(price))
        trade = (target - shares) * price
        fee = abs(trade) * fee_bps / 1e4
        bank = fsum((bank * exp(model.rate * (time - previous)), -trade, -fee, -settlement))
        if not isfinite(bank):
            raise FloatingPointError("Nonfinite hedge balance")
        records.append(Hedge(float(time), float(price), target, bank, float(fee), settlement))
        shares, previous = target, time
    return tuple(records)
