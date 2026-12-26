"""Open-loop portfolio plans with cash liabilities, trading costs and uncertain means."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..datasets.models import instant
from ..numeric import finite_real as _real
from .attribution import aligned
from .estimate import covariance_array


@dataclass(frozen=True)
class FundingPlan:
    as_of: pd.Timestamp
    positions: pd.DataFrame
    trades: pd.DataFrame
    balances: pd.DataFrame
    objective: float
    solver: str


def _root(covariance, names):
    matrix = covariance_array(covariance)
    if not covariance.index.equals(names):
        raise ValueError("Expected aligned risk matrix")
    values, vectors = np.linalg.eigh(matrix)
    return np.sqrt(np.maximum(values, 0.))[:, None]*vectors.T


def funding_plan(forecasts, *, as_of, available_at, holdings, cash, liabilities, covariance,
                 safe_return, risk_aversion, fee_bps, limits, max_weight=1., turnover=None,
                 mean_covariance=None, radius=0.):
    """Plan dollar holdings under deterministic forecasts and period-specific ambiguity.

    Rows are future period ends. Every input must be known at the joint
    availability timestamp. Forecasts are arithmetic total returns, and
    covariance is per period. Limits bound absolute principal traded.
    """
    try:
        import cvxpy as cp
    except ImportError:
        raise RuntimeError("Install CVXPY and Clarabel for funding plans") from None

    cutoff = instant(as_of)
    if instant(available_at) > cutoff:
        raise ValueError("Forecast inputs arrived after the decision")
    if not isinstance(forecasts, pd.DataFrame) or forecasts.empty:
        raise ValueError("Expected nonempty return forecasts")
    dates, names = forecasts.index, forecasts.columns
    ends = pd.DatetimeIndex([instant(t) for t in dates])
    if not ends.is_unique or not ends.is_monotonic_increasing or ends[0] <= cutoff:
        raise ValueError("Expected ordered future period ends")
    if (not isinstance(limits, pd.DataFrame) or not limits.index.equals(dates)
            or not limits.columns.equals(names)):
        raise ValueError("Expected aligned trading limits")
    ch = _root(covariance, names)
    h = aligned(holdings, names, "positions")
    due = aligned(liabilities, dates, "liabilities")
    gross = 1 + forecasts.to_numpy(dtype=float)
    cap = limits.to_numpy(dtype=float)
    bank = _real(cash, "cash")
    wealth = bank + h.sum()
    safe = 1 + _real(safe_return, "cash return")
    gamma = _real(risk_aversion, "risk aversion")
    fee = _real(fee_bps, "fee") / 1e4
    upper = _real(max_weight, "maximum weight")
    radius = _real(radius, "radius")
    if (not np.isfinite(gross).all() or (gross <= 0).any() or not np.isfinite(cap).all()
            or (cap < 0).any() or min(h) < 0 or bank < 0 or wealth <= 0 or min(due) < 0
            or safe <= 0 or gamma <= 0 or not 0 <= fee < 1 or not 0 < upper <= 1 or radius < 0
            or (turnover is not None and _real(turnover, "turnover") < 0)
            or (radius and mean_covariance is None)):
        raise ValueError("Invalid cash, positions, limits, forecasts or risk parameters")
    uncertainty = None if mean_covariance is None else _root(mean_covariance, names)
    n = len(dates)
    x = cp.Variable(forecasts.shape, nonneg=True)
    reserve = cp.Variable(n, nonneg=True)
    opening, liquid = h/wealth, bank/wealth
    penalties, constraints = [], []
    for t in range(n):
        trade = x[t]-opening
        outlay = cp.sum(trade) + fee*cp.norm1(trade)
        constraints.extend([cp.abs(trade) <= cap[t]/wealth, reserve[t] + outlay <= liquid,
                            x[t] <= upper*(cp.sum(x[t])+reserve[t])])
        if turnover is not None:
            constraints.extend([cp.sum(cp.pos(trade)) <= turnover,
                                cp.sum(cp.pos(-trade)) <= turnover])
        risk = .5*gamma*cp.sum_squares(ch @ x[t])
        if radius:
            risk += radius*cp.norm(uncertainty @ x[t], 2)
        penalties.append(risk)
        opening = cp.multiply(x[t], gross[t])
        liquid = reserve[t]*safe - due[t]/wealth
        constraints.append(liquid >= 0)
    problem = cp.Problem(cp.Maximize(cp.sum(opening) + liquid - sum(penalties)), constraints)
    problem.solve(solver="CLARABEL", tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
    if problem.status != "optimal":
        raise ValueError(f"Unable to fund liabilities under limits ({problem.status})")

    # Reconstruct every balance from net trades. Positive gross cash returns and
    # the terminal objective make each reserve inequality tight at the optimum.
    tolerance = 2e-7 * wealth
    levels = np.maximum(x.value, 0.) * wealth
    changes, records = [], []
    penalty = 0.
    for t, position in enumerate(levels):
        change = position - h
        cost = fee*np.abs(change).sum()
        before = bank + h.sum()
        invested_cash = bank - change.sum() - cost
        bank = safe*invested_cash - due[t]
        h = position * gross[t]
        after = bank + h.sum()
        buys = np.maximum(change, 0.).sum()
        sells = np.maximum(-change, 0.).sum()
        if (not np.isfinite(after) or min(bank, invested_cash) < -tolerance
                or abs(invested_cash-reserve.value[t]*wealth) > tolerance
                or np.any(np.abs(change) > cap[t] + tolerance)
                or position.max() > upper*(before-cost) + tolerance
                or (turnover is not None and max(buys, sells) > turnover*wealth + tolerance)):
            raise ArithmeticError("Funding or liquidity constraint failed independent replay")
        variance_cost = .5*gamma*np.linalg.norm(ch @ position)**2/wealth
        ambiguity = radius*np.linalg.norm(uncertainty @ position) if radius else 0.
        penalty += variance_cost + ambiguity
        changes.append(change)
        records.append(dict(opening=before, fees=cost, cash=invested_cash, liability=due[t],
                            closing=after, variance_cost=variance_cost, ambiguity=ambiguity))
    score = after - penalty
    if abs(score - problem.value*wealth) > tolerance:
        raise ArithmeticError("Funding objective mismatch")
    return FundingPlan(cutoff, pd.DataFrame(levels, dates, names), pd.DataFrame(changes, dates, names),
                       pd.DataFrame(records, index=dates), float(score), problem.solver_stats.solver_name)
