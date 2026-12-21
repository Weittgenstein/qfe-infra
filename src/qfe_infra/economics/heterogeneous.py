"""Annual incomplete markets with persistent and transitory labor risk (CE22).

States are ordered by current assets first, current income second. A household
chooses end-of-period assets before observing the next labor efficiency.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import coo_matrix, csr_matrix, eye, vstack
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components


def _finite(*values):
    if any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) for x in values):
        raise ValueError("Expected finite real parameters")


def _count(value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"Expected an integer of at least {minimum}")


def _array(values):
    a = np.asarray(values)
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("Expected a finite numeric array")
    a = a.astype(float)
    a.flags.writeable = False
    return a


def _invariant(p):
    # Solve the marginal law independently of the joint savings distribution.
    lhs = np.eye(len(p)) - p.T
    lhs[-1] = 1.
    rhs = np.zeros(len(p))
    rhs[-1] = 1.
    mass = np.linalg.solve(lhs, rhs)
    if np.min(mass) <= 0 or np.max(abs(mass @ p - mass)) > 1e-12:
        raise ArithmeticError("Unstable labor distribution")
    return mass


@dataclass(frozen=True)
class Income:
    """Finite efficiency process. The invariant mean must equal one."""
    efficiency: np.ndarray
    transition: np.ndarray

    def __post_init__(self):
        z, p = _array(self.efficiency), _array(self.transition)
        if (z.ndim != 1 or not len(z) or min(z) <= 0 or p.shape != (len(z), len(z))
                or np.min(p) < 0 or np.max(abs(p.sum(axis=1)-1)) > 1e-13
                or connected_components(csr_matrix(p), connection="strong")[0] != 1
                or abs(_invariant(p) @ z - 1) > 1e-10):
            raise ValueError("Expected a positive, normalized, irreducible labor process")
        object.__setattr__(self, "efficiency", z)
        object.__setattr__(self, "transition", p)

    @property
    def weights(self):
        return _invariant(self.transition)


def rouwenhorst(states=5, persistence=.9, log_sd=.35, *, transitory_sd=.1):
    """Approximate stationary log efficiency, adding independent two-point noise.

    log_sd is the *unconditional* persistent standard deviation. Log moments
    and serial correlation refer to the persistent component before iid noise.
    """
    _count(states, 2)
    _finite(persistence, log_sd, transitory_sd)
    if abs(persistence) >= 1 or log_sd <= 0 or transitory_sd < 0:
        raise ValueError("Invalid log income process")
    same = (1+persistence)/2
    p = np.ones((1, 1))
    for n in range(2, states+1):
        q = np.zeros((n, n))
        q[:-1, :-1] += same*p
        q[1:, 1:] += same*p
        q[:-1, 1:] += (1-same)*p
        q[1:, :-1] += (1-same)*p
        q[1:-1] *= .5
        p = q
    logs = np.linspace(-1, 1, states)*np.sqrt(states-1)*log_sd
    if transitory_sd:
        p = np.kron(p, np.full((2, 2), .5))
        logs = (logs[:, None]+[-transitory_sd, transitory_sd]).ravel()
    efficiency = np.exp(logs - logs.max())
    return Income(efficiency / (_invariant(p) @ efficiency), p)


@dataclass(frozen=True)
class Savings:
    """CRRA utility with a fixed lower bound and a numerical upper bound."""
    beta: float = .96
    gamma: float = 2.
    floor: float = 0.
    ceiling: float = 80.
    points: int = 161

    def __post_init__(self):
        _finite(self.beta, self.gamma, self.floor, self.ceiling)
        _count(self.points, 4)
        if not (0 < self.beta < 1 and self.gamma > 0 and self.floor <= 0 < self.ceiling):
            raise ValueError("Invalid preferences or bounds")

    @property
    def grid(self):
        grid = self.floor + (self.ceiling-self.floor)*np.linspace(0, 1, self.points)**2
        grid[-1] = self.ceiling
        return grid


def _egm(a, gamma, discount, resources, future_mu):
    # Invert the Euler equation on the savings grid, then impose the bounds.
    endogenous = a[:, None] + (discount*future_mu)**(-1/gamma)
    if not np.isfinite(endogenous).all() or (np.diff(endogenous, axis=0) <= 0).any():
        raise ArithmeticError("Nonmonotone endogenous grid")
    return np.column_stack([np.interp(x, endog, a) for x, endog in zip(resources.T, endogenous.T)])


def _lottery(grid, values):
    """Adjacent nodes reproducing a continuous policy's first moment."""
    if (values.min() < grid[0]-1e-12 or values.max() > grid[-1]+1e-12
            or not np.isfinite(values).all()):
        raise ValueError("Policy exceeds the state grid")
    low = np.clip(np.searchsorted(grid, values, side="right")-1, 0, len(grid)-2)
    prob = (values-grid[low])/(grid[low+1]-grid[low])
    return low, np.clip(prob, 0., 1.)


def _advance(mass, low, prob, p):
    # Reuse one human capital transition across asset nodes. This avoids
    # forming a dense (assets × income)² transition matrix.
    count = mass.shape[1]
    idx = (low*count+np.arange(count)).ravel()
    right = np.bincount(idx+count, (mass*prob).ravel(), minlength=mass.size)
    left = np.bincount(idx, (mass*(1-prob)).ravel(), minlength=mass.size)
    return (left+right).reshape(mass.shape) @ p


def _joint_mass(low, prob, p):
    """Sparse stationary law. An independent forward pass checks row ordering."""
    n, k = low.shape
    current, future = np.nonzero(p)
    rows = k*np.arange(n)[:, None] + current
    cols = low[:, current]*k + future
    right = prob[:, current]
    transition = p[current, future]
    indices = np.tile(rows.ravel(), 2), np.r_[cols.ravel(), cols.ravel()+k]
    values = np.r_[((1-right)*transition).ravel(), (right*transition).ravel()]
    law = coo_matrix((values, indices), shape=(n*k, n*k)).tocsr()
    constrained = vstack([(law.T-eye(n*k)).tocsr()[:-1], np.ones((1, n*k))], format="csc")
    rhs = np.zeros(n*k)
    rhs[-1] = 1.
    mass = spsolve(constrained, rhs).reshape(low.shape)
    if not np.isfinite(mass).all() or np.min(mass) < -1e-10:
        raise ArithmeticError("Invalid invariant distribution")
    mass = np.maximum(mass, 0)
    if abs(_advance(mass, low, prob, p)-mass).sum() > 1e-10:
        raise ArithmeticError("Inaccurate stationary distribution")
    return mass


def _fixed_point(pref, rate, resources, transition, max_iter):
    """Return consumption, saving, invariant mass and iteration count."""
    a, gamma = pref.grid, pref.gamma
    if resources[0].min() <= a[0] or not np.isfinite(resources).all():
        raise ValueError("No feasible consumption at the asset floor")
    if rate <= -1 or pref.beta*(1+rate) >= 1:
        raise ValueError("Need a positive gross rate and discounted gross return below one")
    c = resources - a[0]
    for iteration in range(1, max_iter+1):
        saving = _egm(a, gamma, pref.beta*(1+rate), resources, c**(-gamma) @ transition.T)
        updated = resources - saving
        if (updated <= 0).any():
            raise ArithmeticError("Nonpositive consumption")
        change = np.max(abs(updated-c))
        c = updated
        if change < 2e-10:
            break
    else:
        raise ArithmeticError("Savings policy did not converge")
    low, prob = _lottery(a, saving)
    mass = _joint_mass(low, prob, transition)
    if (abs(mass.sum()-1) > 1e-10 or mass.min() < 0 or not np.isfinite(mass).all()
            or abs(np.sum(mass*(a[:, None]-saving))) > 1e-8):
        raise ArithmeticError("Invalid stationary distribution")
    return c, saving, mass/mass.sum(), iteration


def _residuals(pref, rate, c, saving, mass, transition):
    # Interpolate consumption separately at each successor, then form the
    # conditional expectations. EGM instead inverts expected marginal utility.
    low, prob = _lottery(pref.grid, saving)
    expected = np.zeros_like(c)
    for j, values in enumerate(c.T):
        next_c = (1-prob)*values[low] + prob*values[low+1]
        expected += transition[:, j] * (c/next_c)**pref.gamma
    error = 1-pref.beta*(1+rate)*expected
    error[saving == pref.floor] = np.minimum(error[saving == pref.floor], 0.)
    error[saving == pref.ceiling] = np.maximum(error[saving == pref.ceiling], 0.)
    return dict(euler_max=float(abs(error).max()), euler_mean=float(np.sum(mass*abs(error))),
                euler_mass_over_1pct=float(mass[abs(error)>.01].sum()),
                floor_mass=float(mass[0].sum()), ceiling_mass=float(mass[-1].sum()),
                stationary_l1=float(abs(mass-_advance(mass, low, prob, transition)).sum()))


def _quantile(grid, weights, probability):
    _finite(probability)
    if not 0 < probability < 1:
        raise ValueError("Expected an interior probability")
    return float(grid[np.searchsorted(np.cumsum(weights), probability)])


@dataclass(frozen=True)
class SteadyState:
    """Policy functions and the joint invariant law, all shaped (grid, income)."""
    preferences: Savings
    income: Income
    rate: float
    wage: float
    transfer: float
    consumption: np.ndarray
    saving: np.ndarray
    mass: np.ndarray
    diagnostics: dict

    @property
    def assets(self):
        return float(self.preferences.grid @ self.mass.sum(axis=1))

    def quantile(self, probability):
        return _quantile(self.preferences.grid, self.mass.sum(axis=1), probability)

    def advance(self, mass):
        """Propagate a normalized joint mass under this stationary policy."""
        m = _array(mass)
        if m.shape != self.mass.shape or m.min() < 0 or abs(m.sum()-1) > 1e-10:
            raise ValueError("Expected a probability matrix on the solved state grid")
        return _advance(m, *_lottery(self.preferences.grid, self.saving), self.income.transition)


def stationary(income, preferences=Savings(), *, rate=.02, wage=1., transfer=0., max_iter=10000):
    """Solve the fixed-price household problem by endogenous grid iteration."""
    _count(max_iter)
    _finite(rate, wage, transfer)
    if wage <= 0:
        raise ValueError("Expected positive wage")
    a = preferences.grid
    cash = np.add.outer((1+rate)*a, wage*income.efficiency+transfer)
    c, policy, mass, it = _fixed_point(preferences, rate, cash, income.transition, max_iter)
    diagnostics = _residuals(preferences, rate, c, policy, mass, income.transition)
    gap = abs(np.sum(mass*c) - wage - transfer - rate * (a @ mass.sum(axis=1)))
    if gap > 1e-8 or np.max(abs(mass.sum(axis=0)-income.weights)) > 1e-10:
        raise ArithmeticError("Stationary budget or income distribution mismatch")
    diagnostics.update(budget_error=float(gap), policy_iterations=it)
    return SteadyState(preferences, income, rate, wage, transfer, c, policy, mass, diagnostics)


def _clear(solve, bracket, kind):
    lo, hi = bracket
    _finite(lo, hi)
    if lo >= hi:
        raise ValueError("Invalid clearing bracket")
    rate = brentq(lambda r: solve(r)[0], lo, hi, xtol=1e-12, rtol=1e-12)
    gap, state = solve(rate)
    if abs(gap) > 1e-7 or state.diagnostics["ceiling_mass"] > 1e-5:
        raise ArithmeticError("Market residual or mass at the artificial ceiling too large")
    state.diagnostics.update(market=kind, asset_gap=float(gap))
    return state


def aiyagari(income, preferences=Savings(), *, alpha=.33, delta=.06, bracket=None):
    """Clear capital with competitive Cobb–Douglas production and unit labor."""
    _finite(alpha, delta)
    if not (0 < alpha < 1 and 0 < delta < 1):
        raise ValueError("Expected interior capital share and depreciation")

    def solve(r):
        if r <= -delta:
            raise ValueError("Nonpositive rental rate")
        k = (alpha/(r+delta))**(1/(1-alpha))
        state = stationary(income, preferences, rate=r, wage=(1-alpha)*k**alpha)
        return state.assets-k, state

    if bracket is None:
        bracket = (-delta/2, .999*(1/preferences.beta-1))
    state = _clear(solve, bracket, "capital")
    k = state.assets
    goods = float(np.sum(state.mass*state.consumption) + delta*k - k**alpha)
    if abs(goods) > 1e-7:
        raise ArithmeticError("Goods market did not clear")
    state.diagnostics["goods_gap"] = goods
    return state


def huggett(income, preferences, *, supply=0., bracket=(-.06, .04)):
    """Clear a one-period bond with lump-sum debt service and no capital."""
    _finite(supply)
    if not (preferences.floor < supply < preferences.ceiling):
        raise ValueError("Bond supply must lie strictly inside the grid")
    if supply == 0 and preferences.floor >= 0:
        raise ValueError("Zero net supply needs a borrowing margin")

    def solve(r):
        state = stationary(income, preferences, rate=r, transfer=-r*supply)
        return state.assets-supply, state

    return _clear(solve, bracket, "bond")
