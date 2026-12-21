"""Long-only allocation with annualized covariance and explicitly dated inputs."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize

from .attribution import aligned
from .estimate import covariance_array


@dataclass(frozen=True)
class Limits:
    budget: float = 1.
    max_weight: float = 1.
    max_sector: float | None = None
    max_turnover: float | None = None
    max_volatility: float | None = None

    def __post_init__(self):
        if not 0 < self.budget <= 1 or not 0 < self.max_weight <= 1:
            raise ValueError("Invalid invested budget or weight cap")
        if self.max_sector is not None and not 0 < self.max_sector <= 1:
            raise ValueError("Invalid sector cap")
        if self.max_turnover is not None and not 0 <= self.max_turnover <= 1:
            raise ValueError("Invalid turnover cap")
        if self.max_volatility is not None and not (0 < self.max_volatility < np.inf):
            raise ValueError("Invalid volatility cap")


def optimize(covariance, *, method="min_variance", limits=Limits(), expected=None,
             risk_aversion=5., sectors=None, current=None):
    """Solve for a fixed invested fraction, keeping the remaining wealth in cash."""
    matrix = covariance_array(covariance)
    names = covariance.index
    n = len(names)
    budget, cap = limits.budget, limits.max_weight
    if n * cap < budget - 1e-12:
        raise ValueError("Infeasible weight cap")
    if method not in ("min_variance", "risk_parity", "mean_variance"):
        raise ValueError("Unknown portfolio objective")
    if method != "mean_variance" and expected is not None:
        raise ValueError("Expected returns only apply to mean_variance")
    start = np.full(n, budget / n)
    scale = max(float(matrix.diagonal().max()), 1e-12)
    floor = 0.
    if method == "risk_parity":
        if np.linalg.eigvalsh(matrix)[0] <= 0:
            raise ValueError("Risk parity requires positive definite covariance")
        floor = min(1e-10, budget / (2 * n))

        def objective(w):
            # Scale-invariant risk budgeting. The interior optimum equalizes w_i (Cw)_i.
            product = matrix @ w
            variance = w @ product
            return (.5 * np.log(variance) - np.log(w).mean(),
                    product / variance - 1 / (n * w))
    else:
        reward = np.zeros(n)
        if method == "mean_variance":
            if not isfinite(risk_aversion) or risk_aversion <= 0:
                raise ValueError("Risk aversion must be positive")
            reward = aligned(expected, names, "annual returns") / risk_aversion

        def objective(w):
            product = matrix @ w
            return ((.5 * product - reward) @ w / scale, (product - reward) / scale)

    groups = None
    if limits.max_sector is not None:
        if (not isinstance(sectors, pd.Series) or not sectors.index.equals(names)
                or sectors.isna().any() or sectors.eq("").any()):
            raise ValueError("Expected complete aligned sector labels")
        # A filtered categorical panel can retain empty groups. Only observed
        # sectors impose constraints or participate in the feasible start.
        if isinstance(sectors.dtype, pd.CategoricalDtype):
            sectors = sectors.cat.remove_unused_categories()
        groups = pd.get_dummies(sectors, dtype=float).to_numpy().T
        capacity = np.minimum(groups.sum(axis=1) * cap, limits.max_sector)
        if capacity.sum() < budget - 1e-12:
            raise ValueError("Infeasible sector cap")
        start = groups.T @ (capacity * budget / capacity.sum() / groups.sum(axis=1))

    bounds = [(floor, cap)] * n
    constraints = []
    turn = limits.max_turnover
    if turn is not None:
        if (not isinstance(current, pd.Series) or not current.index.is_unique
                or not names.isin(current.index).all()):
            raise ValueError("Provide current weights including all candidates")
        before = aligned(current, current.index, "current weights", weights=True)
        held = current.loc[names].to_numpy(dtype=float)
        # Total sales = total purchases + prior exposure - new budget.
        # Additional names in current are mandatory exits.
        buys = turn - max(0., before.sum() - budget)
        if abs(before.sum() - budget) > turn + 1e-12 or budget - np.minimum(held, cap).sum() > buys + 1e-12:
            raise ValueError("Infeasible turnover cap")
        start = np.r_[start, np.maximum(start - held, 0)]
        bounds += [(0., 1.)] * n
        identity = np.eye(n)
        constraints.extend([
            LinearConstraint(np.c_[identity, -identity], -np.inf, held),
            LinearConstraint(np.r_[np.zeros(n), np.ones(n)], -np.inf, max(0., buys)),
        ])
    extra = len(start) - n
    constraints.append(LinearConstraint(np.r_[np.ones(n), np.zeros(extra)], budget, budget))
    if groups is not None:
        constraints.append(LinearConstraint(np.pad(groups, ((0, 0), (0, extra))),
                                            -np.inf, limits.max_sector))
    if limits.max_volatility is not None:
        variance_limit = limits.max_volatility ** 2
        constraints.append(dict(
            type="ineq", fun=lambda z: (variance_limit - z[:n] @ matrix @ z[:n]) / scale,
            jac=lambda z: np.r_[-2 * matrix @ z[:n] / scale, np.zeros(extra)]))

    def loss(z):
        value, gradient = objective(z[:n])
        return value, np.r_[gradient, np.zeros(extra)]

    solution = minimize(loss, start, method="SLSQP", jac=True, bounds=bounds,
                        constraints=constraints, options={"ftol": 1e-11, "maxiter": 500})
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError(f"Optimization failed or infeasible: {solution.message}")
    w = solution.x[:n]
    if abs(w.sum() - budget) > 1e-9:
        raise ValueError("Solution violates invested budget")
    w = w * (budget / w.sum())
    if w.min() < 0 or w.max() > cap + 1e-12:
        raise ValueError("Solution violates portfolio bounds")
    if groups is not None and (groups @ w > limits.max_sector + 1e-9).any():
        raise ValueError("Solution violates sector cap")
    if turn is not None:
        purchases = np.maximum(w - held, 0).sum()
        if max(purchases, purchases + before.sum() - budget) > turn + 1e-9:
            raise ValueError("Solution violates turnover cap")
    if limits.max_volatility is not None and np.sqrt(max(0., w @ matrix @ w)) > limits.max_volatility + 1e-9:
        raise ValueError("Solution violates volatility cap")
    return pd.Series(w, index=names, name="target_weight")
