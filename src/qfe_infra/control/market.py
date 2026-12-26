"""Frictionless, fractional-share settlement on an exogenous price path."""
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import exp, isclose

import numpy as np

from ..numeric import finite_array as _array, finite_real as _real


@dataclass(frozen=True)
class Market:
    """Annual short rate, arithmetic P drifts and instantaneous return covariance."""
    rate: float
    drift: tuple[float, ...]
    covariance: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        rate = _real(self.rate, "rate")
        mu = _array(self.drift, "drift")
        cov = _array(self.covariance, "covariance")
        if (mu.ndim != 1 or not mu.size or cov.shape != (mu.size, mu.size)
                or not np.allclose(cov, cov.T, rtol=0, atol=1e-14)):
            raise ValueError("Inconsistent market or asymmetric covariance")
        cov = (cov + cov.T) / 2
        try:
            np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            raise ValueError("Expected positive definite covariance") from None
        object.__setattr__(self, "rate", rate)
        object.__setattr__(self, "drift", tuple(mu))
        object.__setattr__(self, "covariance", tuple(map(tuple, cov)))


@dataclass(frozen=True)
class Observation:
    time: float
    prices: tuple[float, ...]
    shares: tuple[float, ...]
    cash: float

    @property
    def wealth(self) -> float:
        return self.cash + float(np.dot(self.shares, self.prices))


@dataclass(frozen=True)
class Control:
    """Risky weights on post-withdrawal wealth, fixed cash withdrawal at the open."""
    weights: tuple[float, ...]
    withdrawal: float = 0.


@dataclass(frozen=True)
class Limits:
    max_gross: float = 1.
    short: bool = False
    borrow: bool = False

    def __post_init__(self):
        if (_real(self.max_gross, "gross limit") < 0 or type(self.short) is not bool
                or type(self.borrow) is not bool):
            raise ValueError("Invalid limits")

    def check(self, action: Control, state: Observation) -> Control:
        w = _array(action.weights, "weights")
        if (w.shape != (len(state.prices),) or np.abs(w).sum() > self.max_gross
                or (not self.short and (w < 0).any()) or (not self.borrow and w.sum() > 1)):
            raise ValueError("Infeasible weights")
        amount = _real(action.withdrawal, "withdrawal")
        if not 0 <= amount < _real(state.wealth, "wealth"):
            raise ValueError("Infeasible withdrawal")
        return Control(tuple(w), amount)


@dataclass(frozen=True)
class Interval:
    open_time: float
    opens: tuple[float, ...]
    close_time: float
    closes: tuple[float, ...]


@dataclass(frozen=True)
class Settlement:
    observed: Observation
    requested: Control
    before: Observation
    after: Observation
    close: Observation


def simulate(market: Market, wealth: float, initial_prices, intervals: Iterable[Interval],
             policy: Callable[[Observation], Control], *, limits=Limits()) -> list[Settlement]:
    """Start in cash at time zero. Invalid decisions or fills terminate the path."""
    n = len(market.drift)

    def mark(t, prices, shares, cash):
        prices = _array(prices, "prices")
        if prices.shape != (n,) or np.any(prices <= 0):
            raise ValueError("Expected positive price per asset")
        state = Observation(t, tuple(prices), tuple(shares), _real(cash, "cash"))
        if _real(state.wealth, "wealth") <= 0:
            raise ValueError("Insolvent account")
        return state

    state = mark(0., initial_prices, np.zeros(n), wealth)
    ledger = []
    for interval in intervals:
        action = limits.check(policy(state), state)
        t = _real(interval.open_time, "open time")
        end = _real(interval.close_time, "close time")
        if not state.time < t < end:
            raise ValueError("Expected strictly later open and close")
        before = mark(t, interval.opens, state.shares, state.cash * exp(market.rate * (t - state.time)))
        limits.check(action, before)
        net = before.wealth - action.withdrawal
        shares = net * np.asarray(action.weights) / before.prices
        cash = before.cash - action.withdrawal - np.dot(shares - before.shares, before.prices)
        after = mark(t, before.prices, shares, cash)
        if not isclose(after.wealth, net, rel_tol=1e-12, abs_tol=1e-12):
            raise ArithmeticError("Self-financing check failed")
        close = mark(end, interval.closes, shares, cash * exp(market.rate * (end - t)))
        ledger.append(Settlement(state, action, before, after, close))
        state = close
    return ledger
