"""Nontradable endowments and terminal debt on a finite scenario tree."""
from dataclasses import dataclass

import numpy as np

from ..numeric import finite_array as _array, finite_real as _real
from .preferences import positive


@dataclass(frozen=True)
class IncomeSolution:
    weights: tuple[np.ndarray, ...]
    wealth: tuple[np.ndarray, ...]
    probabilities: np.ndarray
    surplus: np.ndarray
    shortfall_probability: float
    mean_shortfall: float
    projected_gradient: float


def solve_income(risky_gross, *, safe_gross, wealth, income, income_risk, correlation,
                 liability, gamma, floor, max_weight=1.):
    """Choose one risky fraction per observable history before receiving current income.

    Symmetric binary innovations each period, independent over time. Income is
    paid at the end of the period, and debt is due after the last payment.
    Below the positive surplus floor use the tangent extension of CRRA.
    """
    from scipy.optimize import minimize

    safe = positive(safe_gross, "safe gross")
    initial = positive(wealth, "wealth")
    gamma = positive(gamma, "risk aversion")
    threshold = positive(floor, "utility floor") / initial
    debt = _real(liability, "liability")
    risk = _real(income_risk, "income risk")
    corr = _real(correlation, "correlation")
    cap = _real(max_weight, "weight cap")
    returns = _array(risky_gross, "risky returns")
    wages = _array(income, "income")
    if (returns.shape != (2,) or not 0 < returns[0] < returns[1] or debt < 0
            or not 0 <= risk <= 1 or abs(corr) > 1 or not 0 <= cap <= 1 or abs(gamma-1) <= 1e-9
            or wages.ndim != 1 or not 1 <= len(wages) <= 5 or (wages < 0).any()):
        raise ValueError("Invalid income or investment tree")
    # Children are low/low, low/high, high/low, high/high, in that order.
    prob = (1 + corr*np.array([1., -1., -1., 1.]))/4
    excess = returns.repeat(2)-safe
    multipliers = 1 + risk*np.array([-1., 1., -1., 1.])
    mass = [np.ones(1)]
    for _ in wages:
        mass.append(np.outer(mass[-1], prob).ravel())
    edges = np.cumsum([len(row) for row in mass[:-1]])
    q = 1-gamma

    def evaluate(policy):
        controls = np.split(policy, edges[:-1])
        paths = [np.ones(1)]
        gross = []
        for x, wage in zip(controls, wages):
            growth = safe + np.outer(x, excess)
            gross.append(growth)
            paths.append((paths[-1][:, None]*growth + wage/initial*multipliers).ravel())
        net = paths[-1] - debt/initial
        base = np.maximum(net, threshold)
        marginal = base**(-gamma)
        utility = base**q/q + marginal*(net-base)
        # Back-propagate the state prices through each realized budget constraint.
        shadow = mass[-1]*marginal
        gradient = []
        for w, r in reversed(list(zip(paths[:-1], gross))):
            children = shadow.reshape(-1, 4)
            gradient.append(w*(children @ excess))
            shadow = (children*r).sum(axis=1)
        return -float(mass[-1] @ utility), -np.concatenate(gradient[::-1]), paths

    def objective(x):
        return evaluate(x)[:2]

    result = minimize(objective, np.full(edges[-1], cap/2), method="L-BFGS-B", jac=True,
                      bounds=[(0., cap)]*edges[-1],
                      options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000, "maxls": 60})
    _, grad, paths = evaluate(result.x)
    residual = float(np.max(abs(result.x-np.clip(result.x-grad, 0., cap))))
    if not result.success or not np.isfinite(residual) or residual > 1e-6:
        raise ArithmeticError("Income policy failed projected optimality check")
    levels = tuple(a*initial for a in paths)
    surplus = levels[-1]-debt
    return IncomeSolution(tuple(np.split(result.x, edges[:-1])), levels, mass[-1], surplus,
                          float(mass[-1] @ (surplus < 0)), float(mass[-1] @ np.maximum(-surplus, 0.)),
                          residual)
