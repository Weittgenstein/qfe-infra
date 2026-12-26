"""European payoffs under a constant-rate money-market numeraire."""

from dataclasses import dataclass
from math import erfc, exp, isfinite, log, sqrt
from typing import Literal

import numpy as np

from ..numeric import finite_real as _real
from ..stochastic import GBM, brownian_increments


@dataclass(frozen=True, kw_only=True)
class EuropeanOption:
    """One share, no dividends. Maturity is remaining time in model years."""

    kind: Literal["call", "put"]
    strike: float
    maturity: float

    def __post_init__(self):
        for key in ("strike", "maturity"):
            object.__setattr__(self, key, _real(getattr(self, key), key))
        if self.kind not in ("call", "put") or self.strike <= 0 or self.maturity < 0:
            raise ValueError("Expected call or put, positive strike and nonnegative maturity")

    @property
    def sign(self):
        return 1 if self.kind == "call" else -1

    def payoff(self, terminal):
        return np.maximum(self.sign * (terminal - self.strike), 0.0)


def _discounted_strike(model, option):
    value = option.strike * exp(-model.rate * option.maturity)
    if not 0 < value < float("inf"):
        raise FloatingPointError("Unrepresentable discounted strike")
    return value


def _cdf(x):
    return .5 * erfc(-x / sqrt(2))


def black_scholes(model: GBM, option: EuropeanOption) -> float:
    """Analytic value. Evaluate the out-of-the-money side and use parity for intrinsic value."""
    pv = _discounted_strike(model, option)
    intrinsic = max(option.sign * (model.spot - pv), 0.)
    vol = model.volatility * sqrt(option.maturity)
    if vol == 0:
        return intrinsic
    d1 = (log(model.spot) - log(pv)) / vol + .5 * vol
    d2 = d1 - vol
    if model.spot <= pv:
        premium = model.spot * _cdf(d1) - pv * _cdf(d2)
    else:
        premium = pv * _cdf(-d2) - model.spot * _cdf(-d1)
    return intrinsic + max(0., premium)


@dataclass(frozen=True)
class Estimate:
    price: float
    standard_error: float | None
    interval_95: tuple[float, float] | None
    paths: int
    seed: int
    positive_payoffs: int


def _estimate(samples, seed, *, count, expected):
    paths = len(samples)
    value = float(samples.mean())
    se = float(samples.std(ddof=1) / sqrt(paths))
    if not isfinite(value) or not isfinite(se):
        raise FloatingPointError("Nonfinite Monte Carlo estimate")
    if se == 0:
        return Estimate(value, None, None, paths, seed, count)
    # An asymptotic interval with only a few contributors can be misleading.
    # This is a reporting screen, not a finite-sample coverage guarantee.
    half = 1.959963984540054 * se
    interval = (value - half, value + half) if min(expected, count) >= 30 else None
    return Estimate(value, se, interval, paths, seed, count)


def monte_carlo(model: GBM, option: EuropeanOption, *, paths: int, seed: int,
                sampling: Literal["plain", "importance"] = "plain") -> Estimate:
    """Discounted Q payoffs. Optionally shift the sampling mean to a rare exercise boundary."""
    if sampling not in ("plain", "importance"):
        raise ValueError("Expected plain or importance sampling")
    if type(paths) is not int or paths < 2 or type(seed) is not int or seed < 0:
        raise ValueError("Expected at least two independent paths and a nonnegative integer seed")
    pv = _discounted_strike(model, option)
    if option.maturity == 0 or model.volatility == 0:
        value = max(option.sign * (model.spot - pv), 0.)
        return Estimate(value, 0., (value, value), paths, seed, paths if value else 0)
    grid = (0., option.maturity)
    dw = brownian_increments(grid, paths=paths, seed=seed)[:, :, 0]
    root = sqrt(option.maturity)
    vol = model.volatility * root
    boundary = (log(pv) - log(model.spot)) / vol + .5 * vol
    tilt = boundary if sampling == "importance" and option.sign * boundary > 0 else 0.
    terminal = model.paths(grid, dw + tilt * root)[:, -1]
    samples = exp(-model.rate * option.maturity) * option.payoff(terminal)
    hits = samples > 0
    if tilt:
        # At a hit the log likelihood ratio is nonpositive. Avoid 0 * inf on misses.
        samples[hits] *= np.exp(-tilt * dw[hits, 0] / root - .5 * tilt**2)
        if np.any(samples[hits] == 0):
            raise FloatingPointError("Importance weight underflow")
    return _estimate(samples, seed, count=int(hits.sum()),
                     expected=paths * _cdf(option.sign * (tilt - boundary)))
