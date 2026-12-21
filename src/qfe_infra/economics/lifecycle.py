"""CE22 finite-life participation in a bond and a risky fund."""
from dataclasses import dataclass

import numpy as np

from .heterogeneous import _advance, _array, _count, _finite, _lottery


@dataclass(frozen=True)
class LifeCycle:
    """Policies indexed by age, beginning wealth and labor efficiency."""
    grid: np.ndarray
    consumption: np.ndarray
    saving: np.ndarray
    risky_share: np.ndarray
    value: np.ndarray
    conditional_mass: np.ndarray
    survival_to_age: np.ndarray
    expected_estate: np.ndarray

    def mean(self, policy):
        """Conditional expectation among those alive at each model age."""
        if np.shape(policy) != self.conditional_mass.shape:
            raise ValueError("Expected an age and state panel")
        return (self.conditional_mass*policy).sum(axis=(1, 2))


def solve_lifecycle(income, preferences, *, earnings, retirement, survival, rate=.01,
                    excess=(-.12, .2), probability=(.5, .5), shares=(0., .5, 1.)):
    """Maximize expected discounted CRRA utility with independent death risk.

    Earnings are means by age. From index retirement onward they are fixed
    pensions. Alive households can hold any listed risky share of their
    nonnegative savings. Fund outcomes are independent of labor and death.
    A decedent leaves the realized portfolio to an external estate.
    """
    _count(retirement)
    _finite(rate)
    y, stay, returns, probs, weights = map(_array, (earnings, survival, excess, probability, shares))
    a = preferences.grid
    if (preferences.floor != 0 or y.ndim != 1 or retirement >= len(y) or y.min() <= 0
            or stay.shape != y.shape or stay[-1] != 0 or np.any(stay[:-1] <= 0) or max(stay) > 1
            or returns.ndim != 1 or probs.shape != returns.shape or not probs.size
            or min(probs) <= 0 or abs(probs.sum()-1) > 1e-13 or weights.ndim != 1
            or not weights.size or weights[0] != 0 or np.any(np.diff(weights) <= 0)
            or weights[-1] > 1 or rate <= -1 or 1+rate+returns.min() <= 0):
        raise ValueError("Invalid ages, income, survival, returns, probabilities or portfolio menu")
    gross = 1+rate+weights[:, None]*returns
    next_wealth = gross[:, :, None]*a
    # Prohibit actions that leave the grid in any positive-probability state.
    feasible = next_wealth.max(axis=1) <= a[-1]
    low, right = _lottery(a, np.minimum(next_wealth, a[-1]))
    productivity = income.efficiency
    shape = (len(y), len(a), len(productivity))
    values, spending = np.empty(shape), np.empty(shape)
    actions = np.zeros(shape, dtype=np.intp)
    funds = np.zeros(shape, dtype=np.intp)
    gamma = preferences.gamma
    for t in reversed(range(len(y))):
        resources = a[:, None] + y[t]*(productivity if t < retirement else np.ones_like(productivity))
        if t == len(y)-1:
            spending[t] = resources
            values[t] = np.log(resources) if gamma == 1 else np.expm1((1-gamma)*np.log(resources))/(1-gamma)
            continue
        future = values[t+1] @ income.transition.T
        interpolated = future[low]*(1-right[..., None]) + future[low+1]*right[..., None]
        expected = np.einsum("q,jqaz->jaz", probs, interpolated)
        expected[~feasible] = -np.inf
        fund = expected.argmax(axis=0)
        continuation = preferences.beta*stay[t]*expected.max(axis=0)
        for j, cash in enumerate(resources.T):
            c = cash[:, None]-a
            with np.errstate(divide="ignore", invalid="ignore"):
                utility = np.log(c) if gamma == 1 else np.expm1((1-gamma)*np.log(c))/(1-gamma)
            total = np.where(c > 0, utility+continuation[:, j], -np.inf)
            choice = total.argmax(axis=1)
            actions[t, :, j] = choice
            funds[t, :, j] = fund[choice, j]
            spending[t, :, j] = cash-a[choice]
            values[t, :, j] = total.max(axis=1)
    if np.min(spending) <= 0 or not np.isfinite(values).all():
        raise ArithmeticError("Invalid life-cycle solution")
    mass = np.zeros(shape)
    mass[0, 0] = income.weights
    alive = np.r_[1., np.cumprod(stay[:-1])]
    estate = np.zeros(len(y))
    for t in range(len(y)-1):
        fund, choice = funds[t], actions[t]
        for q, prob in enumerate(probs):
            mass[t+1] += prob*_advance(mass[t], low[fund, q, choice], right[fund, q, choice],
                                       income.transition)
        expected = float(np.sum(mass[t]*a[choice]*(gross @ probs)[fund]))
        if (abs(mass[t+1].sum()-1) > 1e-11
                or abs(expected-a @ mass[t+1].sum(axis=1)) > 1e-9):
            raise ArithmeticError("Portfolio distribution mismatch")
        estate[t] = alive[t]*(1-stay[t])*expected
    return LifeCycle(a, spending, a[actions], weights[funds], values, mass, alive, estate)
