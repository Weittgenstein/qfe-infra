"""Finite-horizon terminal CRRA portfolio choice with proportional turnover costs."""
from dataclasses import dataclass

import numpy as np

from ..numeric import finite_array as _array, finite_real as _real
from .market import Limits
from .preferences import positive


@dataclass(frozen=True)
class Trade:
    weight: float
    trade: float
    fee: float
    cash: float


@dataclass(frozen=True)
class Band:
    lower: float
    upper: float
    cost: float

    def execute(self, wealth, weight):
        """Target a post-cost risky fraction. trade is a signed currency amount."""
        wealth = positive(wealth, "wealth")
        weight = _real(weight, "current weight")
        target = float(np.clip(weight, self.lower, self.upper))
        trade = wealth * (target-weight)/(1 + np.sign(target-weight)*self.cost*target)
        fee = self.cost*abs(trade)
        if weight < 0 or fee >= wealth:
            raise ValueError("Insolvent or short initial position")
        return Trade(target, float(trade), float(fee), float((wealth-fee)*(1-target)))


@dataclass(frozen=True)
class CostSolution:
    """Index k is the number of trading periods remaining, starting at one."""
    bands: tuple[Band, ...]
    grid: np.ndarray
    equivalents: np.ndarray


def solve_costs(risky_gross, probabilities, *, safe_gross, gamma, periods, cost,
                limits=Limits(), borrowing_limit=0., nodes=501):
    """Long-only, i.i.d. returns and terminal marked wealth. Rates are per period."""
    from scipy.optimize import minimize_scalar

    returns = _array(risky_gross, "gross returns")
    prob = _array(probabilities, "probabilities")
    safe = positive(safe_gross, "safe gross return")
    q = 1 - positive(gamma, "risk aversion")
    k = _real(cost, "cost")
    credit = _real(borrowing_limit, "borrowing limit")
    if (returns.ndim != 1 or prob.shape != returns.shape or len(prob) < 2 or (returns <= 0).any()
            or (prob <= 0).any() or abs(prob.sum()-1) > 1e-12 or np.ptp(returns) == 0):
        raise ValueError("Invalid return distribution")
    if (abs(q) <= 1e-9 or not 0 <= k < 1 or credit < 0 or limits.short or type(periods) is not int
            or periods < 1 or type(nodes) is not int or nodes < 3):
        raise ValueError("Invalid or unsupported cost problem")
    cap = min(limits.max_gross, 1 + credit if limits.borrow else 1.)
    # All support points must remain solvent even after selling the entire risky holding.
    if k*cap >= 1 or np.min(safe + cap*((1-k)*returns-safe)) <= 0:
        raise ValueError("Leverage permits insolvency")
    grid = np.linspace(0, cap, nodes)
    bands, values = [], []
    previous = None
    for _ in range(periods):
        def continuation(y):
            gross = safe + np.asarray(y)[..., None]*(returns-safe)
            if previous is not None:
                # Interpolate only inside the band. Outside, wealth after
                # rebalancing and the continuation at the edge are known exactly.
                x = np.asarray(y)[..., None]*returns/gross
                future = np.interp(x, grid, previous)
                future = np.where(x < lower, buy*(1+k*x), future)
                future = np.where(x > upper, sell*(1-k*x), future)
                gross = gross*future
            return np.sum(prob*gross**q, axis=-1)**(1/q)

        def edge(sign):
            def score(y):
                return continuation(y)/(1 + sign*k*y)
            opt = minimize_scalar(lambda y: -score(y), bounds=(0, cap), method="bounded",
                                  options={"xatol": 1e-11})
            if not opt.success:
                raise ArithmeticError("Band optimization failed")
            y = max([0., cap, opt.x], key=score)
            return float(y), float(score(y))

        lower_new, buy_new = edge(1)
        upper_new, sell_new = edge(-1)
        current = continuation(grid)
        lower, buy, upper, sell = lower_new, buy_new, upper_new, sell_new
        if lower > upper + 1e-8:
            raise ArithmeticError("Inverted no-trade band")
        upper = max(lower, upper)
        bands.append(Band(lower, upper, k))
        previous = np.where(grid < lower, buy*(1+k*grid),
                            np.where(grid > upper, sell*(1-k*grid), current))
        values.append(previous)
    return CostSolution(tuple(bands), grid, np.stack(values))
