"""Finite-horizon homothetic solution under constant investment opportunities."""
from dataclasses import dataclass
from math import exp, expm1

import numpy as np

from ..numeric import finite_real as _real
from .market import Control, Market
from .preferences import Preferences, positive


@dataclass(frozen=True)
class MertonSolution:
    weights: tuple[float, ...]
    consumption: float
    value: float

    def target(self, years: float) -> Control:
        """Freeze the flow over a chosen period and withdraw that cash up front."""
        return Control(self.weights, self.consumption * positive(years, "withdrawal period"))


def merton(market: Market, preferences: Preferences, *, remaining: float, wealth: float) -> MertonSolution:
    """Unconstrained continuous trading. At maturity controls are left limits."""
    tau = _real(remaining, "remaining years")
    if tau < 0:
        raise ValueError("Negative remaining horizon")
    wealth = positive(wealth, "wealth")
    excess = np.asarray(market.drift) - market.rate
    weights = np.linalg.solve(market.covariance, excess) / preferences.gamma
    equivalent_rate = market.rate + .5 * float(excess @ weights)
    psi = preferences.elasticity
    growth = (psi - 1) * equivalent_rate - psi * preferences.rho
    annuity = tau if growth == 0 else expm1(growth * tau) / growth
    inverse_propensity = annuity + exp(growth * tau) * preferences.bequest ** (psi - 1)
    q = preferences.q
    value = wealth ** q * inverse_propensity ** (q / (psi - 1)) / q
    return MertonSolution(tuple(weights), positive(wealth / inverse_propensity, "consumption"),
                          _real(value, "value"))
