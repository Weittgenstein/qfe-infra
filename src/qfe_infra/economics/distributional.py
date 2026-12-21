"""CE24 persistent-income HANK with liquid debt and locked pension claims.

Perfect foresight applies only to aggregate price and policy paths. Household
income remains a Markov process. Fiscal balances and returns are in goods.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import solve
from scipy.optimize import brentq, root

from .heterogeneous import (Income, Savings, _advance, _array, _count, _egm, _finite,
                            _fixed_point, _lottery, _residuals)


@dataclass(frozen=True)
class Rules:
    """Quarterly levels. Public purchases and debt use steady quarterly GDP."""
    rate: float = .005
    debt: float = 1.5
    spending: float = .15
    pension: float = 2.
    payout: float = .04
    price_discount: float = .99
    slope: float = .05
    phi_pi: float = 1.5
    phi_y: float = .125

    def __post_init__(self):
        _finite(self.rate, self.debt, self.spending, self.pension, self.payout,
                self.price_discount, self.slope, self.phi_pi, self.phi_y)
        if (self.rate <= -self.payout or self.debt <= 0 or not 0 <= self.spending < 1 or self.pension < 0
                or not 0 < self.payout <= 1 or not 0 < self.price_discount <= 1
                or self.slope <= 0 or self.phi_pi <= 1 or self.phi_y < 0):
            raise ValueError("Invalid monetary, price or fiscal parameters")


def _pensions(income, rules, nodes):
    """A mandatory contribution on potential earnings funds a locked balance."""
    z = income.efficiency
    if rules.pension == 0:
        return z, np.zeros_like(z), income.transition
    _count(nodes, 2)
    grid = rules.pension*z.max()*np.linspace(0, 1, nodes)**2
    balance, efficiency = np.repeat(grid, len(z)), np.tile(z, nodes)
    target = (1-rules.payout)*balance+rules.payout*rules.pension*efficiency
    low, weight = _lottery(grid, target)
    # Lottery preserves the balance in conditional expectation. Its excess
    # variance is a discretization error, so vary the number of pension nodes.
    locations = np.zeros((len(target), nodes))
    rows = np.arange(len(target))
    locations[rows, low] = 1-weight
    locations[rows, low+1] = weight
    p = locations[:, :, None]*np.tile(income.transition, (nodes, 1))[:, None, :]
    return efficiency, balance, p.reshape(len(target), -1)


def _resources(grid, z, h, rules, gross, output, spending):
    tax = spending + (gross-1)*rules.debt + rules.rate*rules.pension
    earnings = output - tax - rules.payout*rules.pension
    return gross*grid[:, None] + earnings*z + (rules.payout+rules.rate)*h


@dataclass(frozen=True)
class HankState:
    """Steady law and policy. Columns index pension balance then efficiency."""
    rules: Rules
    preferences: Savings
    income: Income
    efficiency: np.ndarray
    pension_grid: np.ndarray
    transition: np.ndarray
    consumption: np.ndarray
    saving: np.ndarray
    mass: np.ndarray
    mpc: np.ndarray
    diagnostics: dict


def _slopes(grid, savings, endogenous):
    low, weight = _lottery(grid, savings)
    cols = np.arange(savings.shape[1])
    slope = (grid[low+1]-grid[low])/(endogenous[low+1, cols]-endogenous[low, cols])
    slope[(savings == grid[0]) | (savings == grid[-1])] = 0.
    return low, weight, slope


def hank_steady(income, rules=Rules(), *, preferences=Savings(ceiling=48, points=81),
                pension_nodes=5, beta_bracket=None):
    """Fit the discount factor to liquid debt at fixed real returns.

    The beta in preferences seeds the search but is not itself a target.
    """
    if preferences.ceiling <= rules.debt:
        raise ValueError("Debt must be below the numerical ceiling")
    grid = preferences.grid
    z, h, transition = _pensions(income, rules, pension_nodes)
    gross = 1+rules.rate
    cash = _resources(grid, z, h, rules, gross, 1., rules.spending)

    def solve_beta(beta):
        return _fixed_point(replace(preferences, beta=beta), rules.rate, cash, transition, 10000)

    def gap(beta):
        return grid @ solve_beta(beta)[2].sum(axis=1)-rules.debt

    lo, hi = (.55, min(.9999, .9999/gross)) if beta_bracket is None else beta_bracket
    _finite(lo, hi)
    if not 0 < lo < hi < 1/gross:
        raise ValueError("Invalid discount factor bracket")
    # Start near the supplied factor, avoiding an unnecessary solve very close
    # to the boundary of stationarity when the prior guess brackets the target.
    guess = preferences.beta
    used_guess = lo < guess < hi
    if used_guess:
        if gap(guess) < 0:
            lo = guess
        else:
            hi = guess
    beta, result = brentq(gap, lo, hi, xtol=1e-12, full_output=True)
    pref = replace(preferences, beta=beta)
    c, policy, mass, iterations = solve_beta(beta)
    diagnostics = _residuals(pref, rules.rate, c, policy, mass, transition)
    assets = grid @ mass.sum(axis=1)
    errors = dict(liquid=assets-rules.debt, retirement=np.sum(mass*h)-rules.pension,
                  resources=np.sum(mass*c)+rules.spending-1, labor=np.sum(mass*z)-1)
    if max(map(abs, errors.values())) > 1e-8 or diagnostics["ceiling_mass"] > 1e-5:
        raise ArithmeticError("HANK clearing failed or liquid ceiling too low")
    endogenous = grid[:, None] + (beta*gross*(c**(-pref.gamma) @ transition.T))**(-1/pref.gamma)
    _, _, saving_slope = _slopes(grid, policy, endogenous)
    mpc = 1-saving_slope
    diagnostics.update(clearing={key: float(v) for key, v in errors.items()},
                       mpc=float(np.sum(mass*mpc)), policy_iterations=iterations,
                       beta_evaluations=result.function_calls+int(used_guess))
    return HankState(rules, pref, income, z, h, transition, c, policy, mass, mpc, diagnostics)


def _prices(rules, output_log, shock):
    """Inflation and posted nominal rates in log deviations, returns at receipt."""
    pi = np.empty_like(output_log)
    following = 0.
    for t in reversed(range(len(pi))):
        following = rules.slope*output_log[t] + rules.price_discount*following
        pi[t] = following
    posted = rules.phi_pi*pi + rules.phi_y*output_log + shock
    return pi, posted, np.r_[0., posted]-np.r_[pi, 0.]


def _paths(state, monetary, purchases):
    m = _array(monetary)
    g = np.zeros_like(m) if purchases is None else _array(purchases)
    if m.ndim != 1 or not len(m) or g.shape != m.shape or min(g) < -state.rules.spending:
        raise ValueError("Expected equal policy horizons and nonnegative public purchases")
    return m, g


@dataclass(frozen=True)
class Transition:
    """Levels on the equilibrium path. Real returns include the last payment."""
    output: np.ndarray
    inflation: np.ndarray
    nominal: np.ndarray
    gross_real: np.ndarray
    tax: np.ndarray
    consumption: np.ndarray
    saving: np.ndarray
    mass: np.ndarray
    spending: np.ndarray
    diagnostics: dict


def _evaluate(state, m, g, y):
    rules, pref = state.rules, state.preferences
    a = pref.grid
    z, h = state.efficiency, state.pension_grid
    pi, posted, realized = _prices(rules, y, m)
    gross = (1+rules.rate)*np.exp(realized)
    n = len(m)
    output = np.exp(y)
    purchases = rules.spending+g
    tax = purchases + (gross[:-1]-1)*rules.debt + rules.rate*rules.pension
    c, saving = np.empty((2, n, *state.mass.shape))
    future_c = state.consumption
    # Include the last posted rate in next-period cash and terminal tax.
    # Thereafter aggregate prices and rules return to steady levels.
    for t in reversed(range(n+1)):
        cash = _resources(a, z, h, rules, gross[t], output[t] if t < n else 1.,
                          purchases[t] if t < n else rules.spending)
        if cash[0].min() <= a[0]:
            raise ValueError("Transition makes the debt limit infeasible")
        mu = future_c**(-pref.gamma) @ state.transition.T
        next_rate = gross[t+1] if t < n else 1+rules.rate
        s = _egm(a, pref.gamma, pref.beta*next_rate, cash, mu)
        future_c = cash-s
        if t < n:
            c[t], saving[t] = future_c, s
    masses = np.empty((n+1, *state.mass.shape))
    masses[0] = state.mass
    for t in range(n):
        masses[t+1] = _advance(masses[t], *_lottery(a, saving[t]), state.transition)
    consumption = (c*masses[:-1]).sum(axis=(1, 2))
    assets = (saving*masses[:-1]).sum(axis=(1, 2))
    pension = masses.sum(axis=1) @ h
    switches = (saving == pref.floor) != (state.saving == pref.floor)
    diagnostics = dict(mass_error=float(abs(masses.sum(axis=(1, 2))-1).max()),
                       fund_error=float(abs(pension-rules.pension).max()),
                       asset_error=float(abs(assets-rules.debt).max()),
                       goods_error=float(abs(consumption+purchases-output).max()),
                       switched_mass=float((switches*masses[:-1]).sum(axis=(1, 2)).max()),
                       ceiling_mass=float(masses[:, -1].sum(axis=1).max()),
                       terminal_l1=float(abs(masses[-1]-state.mass).sum()))
    return Transition(output, pi, (1+rules.rate)*np.exp(posted), gross, tax, consumption,
                      saving, masses, purchases, diagnostics), assets-rules.debt


def nonlinear(state, monetary, *, purchases=None, initial=None):
    """Perfect-foresight equilibrium through the last decision date."""
    m, g = _paths(state, monetary, purchases)
    guess = np.zeros_like(m) if initial is None else _array(initial)
    if guess.shape != m.shape:
        raise ValueError("Expected one initial log output per period")
    result = root(lambda y: _evaluate(state, m, g, y)[1], guess, tol=1e-9)
    path, _ = _evaluate(state, m, g, result.x)
    d = path.diagnostics
    d.update(solver_calls=result.nfev, solver_success=bool(result.success))
    # HYBRD can report stagnation at machine precision for a zero shock.
    if (not np.isfinite(path.output).all() or min(path.output) <= 0 or d["ceiling_mass"] > 1e-5
            or max(d[k] for k in ("asset_error", "mass_error", "fund_error", "goods_error")) > 1e-8):
        raise ArithmeticError("Nonlinear equilibrium residual or truncation too large")
    return path


def _tangent(state, y, m, g):
    """Directional derivative of liquid demand at fixed output and policy paths.

    Differentiate both the endogenous-grid interpolant and the mass lottery.
    At interior knots use the right derivative, at a binding floor hold fixed.
    """
    rules, pref = state.rules, state.preferences
    a, p, z = pref.grid, state.transition, state.efficiency
    n = len(m)
    gross = 1+rules.rate
    dr = gross*_prices(rules, y, m)[2]
    c = state.consumption
    marg = c**(-pref.gamma)
    mean = marg @ p.T
    future = (pref.beta*gross*mean)**(-1/pref.gamma)
    low, weight, slope = _slopes(a, state.saving, a[:, None]+future)
    width = a[low+1]-a[low]
    col = np.arange(len(z))
    policy = np.empty((n, *c.shape))
    dc = np.zeros_like(c)
    for t in reversed(range(n+1)):
        cash = (a[:, None] - rules.debt*z)*dr[t]
        if t < n:
            cash += (y[t]-g[t])*z
        interest = dr[t+1]/gross if t < n else 0.
        dgrid = future*((marg*dc/c @ p.T)/mean - interest/pref.gamma)
        ds = slope*(cash - (1-weight)*dgrid[low, col] - weight*dgrid[low+1, col])
        dc = cash-ds
        if t < n:
            policy[t] = ds
    dm = np.zeros_like(state.mass)
    assets = np.empty(n)
    for t in range(n):
        assets[t] = np.sum(dm*state.saving + state.mass*policy[t])
        migration = state.mass*policy[t]/width
        dm = (_advance(dm, low, weight, p) + _advance(migration, low, 1., p)
              - _advance(migration, low, 0., p))
    return assets


@dataclass(frozen=True)
class Jacobian:
    """Rows are output dates, columns are innovation dates."""
    monetary: np.ndarray
    purchases: np.ndarray
    condition: float
    residual: float

    def response(self, monetary, *, purchases=None):
        """First-order output level deviation. Subtract purchases for consumption."""
        m = _array(monetary)
        g = np.zeros_like(m) if purchases is None else _array(purchases)
        if m.shape != (len(self.monetary),) or g.shape != m.shape:
            raise ValueError("Shock and Jacobian horizons differ")
        return self.monetary @ m + self.purchases @ g


def sequence_jacobian(state, periods):
    """Linearize the entire sequence, including the terminal one-period payment."""
    _count(periods)
    zero, identity = np.zeros(periods), np.eye(periods)
    output = np.column_stack([_tangent(state, e, zero, zero) for e in identity])
    monetary = np.column_stack([_tangent(state, zero, e, zero) for e in identity])
    spending = np.column_stack([_tangent(state, zero, zero, e) for e in identity])
    condition = float(np.linalg.cond(output))
    if not np.isfinite(condition) or condition > 1e10:
        raise ArithmeticError("Ill-conditioned equilibrium Jacobian")
    rhs = np.column_stack([monetary, spending])
    responses = solve(output, -rhs)
    residual = float(abs(output @ responses + rhs).max())
    if residual > 1e-9:
        raise ArithmeticError("Linearized equilibrium did not clear")
    return Jacobian(responses[:, :periods], responses[:, periods:], condition, residual)
