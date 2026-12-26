"""Conditional queue, liquidity and execution costs. All forecast volumes are exogenous."""
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd

from ..datasets.models import instant, price
from ..numeric import finite_array as _array, finite_real as _real


def intraday(audit, *, start, end, buckets=13):
    """Summarize a retrospective spread audit. Retain midpoint trades for volume."""
    a, b = instant(start), instant(end)
    if a >= b or type(buckets) is not int or buckets < 1 or not audit.trade_row.is_unique:
        raise ValueError("Invalid clock or duplicate trade")
    eligible = audit.reason.isin(["included", "midpoint", "close", "bad_mark", "stale_mark"])
    data = audit.loc[eligible].sort_values(["Symbol", "time", "trade_row"]).copy()
    if (data.empty or data.time.isna().any() or not data.time.between(a, b, inclusive="left").all()
            or not np.isfinite(data.shares).all() or (data.shares <= 0).any()):
        raise ValueError("Expected eligible positive trade volume inside session")
    data["bucket"] = ((data.time - a) / (b - a) * buckets).astype(int)
    keys = ["Symbol", "bucket"]
    table = data.groupby(keys).agg(shares=("shares", "sum"), prints=("trade_row", "size"))
    idx = pd.MultiIndex.from_product([data.Symbol.unique(), range(buckets)], names=keys)
    table = table.reindex(idx, fill_value=0)
    table["volume_share"] = table.shares / table.groupby(level=0).shares.transform("sum")
    signed = data.loc[data.reason == "included"].copy()
    if not signed.sign.isin([-1, 1]).all() or not np.isfinite(signed.impact_bp).all():
        raise ValueError("Invalid signed markout")
    signed["lag_product"] = signed.sign * signed.groupby(keys).sign.shift()
    return table.join(signed.groupby(keys).agg(signed=("sign", "size"), mean_sign=("sign", "mean"),
                      lag_product=("lag_product", "mean"), impact_bp=("impact_bp", "mean")))


@dataclass(frozen=True)
class QueueRates:
    removals: float
    cancellations: float
    moves: float

    def __post_init__(self):
        if any(_real(getattr(self, key), key) < 0 for key in self.__dataclass_fields__):
            raise ValueError("Negative queue intensity")

    @classmethod
    def fit(cls, *, seconds, ahead_lot_seconds, executed, cancelled_ahead, price_moves):
        """Poisson MLE from fully observed risk sets, including censored exposure."""
        if (_real(seconds, "seconds") <= 0 or _real(ahead_lot_seconds, "exposure") <= 0 or
                any(type(v) is not int or v < 0 for v in (executed, cancelled_ahead, price_moves))):
            raise ValueError("Invalid event counts or exposure")
        return cls(executed/seconds, cancelled_ahead/ahead_lot_seconds, price_moves/seconds)

    def fills(self, *, ahead, size, seconds):
        """Distribution of filled lots before the first price move or deadline."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.linalg import expm_multiply

        if (type(ahead) is not int or type(size) is not int or ahead < 0 or size < 1
                or _real(seconds, "seconds") < 0):
            raise ValueError("Invalid queue or horizon")
        n = ahead + size
        state = np.arange(n)
        depleted = np.maximum(state-ahead, 0)
        advance = self.removals + self.cancellations*np.maximum(ahead-state, 0)
        # 0..n track advances, n is fully filled. A move locks in the number
        # filled so far in one of the following size absorbing states.
        generator = coo_matrix((np.r_[-advance-self.moves, advance, np.full(n, self.moves)],
            (np.r_[state, state+1, n+1+depleted], np.tile(state, 3))), shape=(n+1+size,)*2)
        initial = np.zeros(n+1+size)
        initial[0] = 1.
        mass = expm_multiply(generator.tocsr()*seconds, initial)
        result = np.bincount(np.r_[depleted, size, np.arange(size)], weights=mass)
        if result.min() < -1e-12 or not abs(result.sum()-1.) < 1e-10:
            raise ArithmeticError("Invalid queue probability")
        return result


@dataclass(frozen=True)
class Impact:
    as_of: pd.Timestamp
    days: int
    slope_bp: float
    bootstrap: np.ndarray


def fit_impact(records, *, as_of, draws=999, seed=0):
    """OLS through zero after subtracting spread. Resample whole trading sessions."""
    cutoff = instant(as_of)
    if type(draws) is not int or draws < 2 or type(seed) is not int or seed < 0:
        raise ValueError("Expected draws and seed")
    visible = records.loc[records["known"].map(instant) <= cutoff]
    if (visible.empty or visible.session.isna().any() or visible.order_id.isna().any()
            or not visible.order_id.is_unique or any(instant(t) > instant(k)
                for t, k in zip(visible.completed, visible.known, strict=True))):
        raise ValueError("Invalid parent orders or completion times")
    x, y, half = _array(visible[["participation", "slippage_bp", "halfspread_bp"]], "observations").T
    if (x <= 0).any() or (x > 1).any() or (half < 0).any():
        raise ValueError("Invalid participation or half spread")
    totals = pd.DataFrame(dict(session=visible.session.to_numpy(), xy=x*(y-half),
                               xx=x*x)).groupby("session")[["xy", "xx"]].sum().to_numpy()
    n = len(totals)
    if n < 2:
        raise ValueError("Need observations on multiple dates")
    rng = np.random.default_rng(seed)
    boot = np.empty(draws)
    for i in range(draws):
        xy, xx = totals[rng.integers(n, size=n)].sum(axis=0)
        boot[i] = xy/xx
    return Impact(cutoff, n, float(totals[:, 0].sum()/totals[:, 1].sum()), boot)


@dataclass(frozen=True)
class Schedule:
    shares: np.ndarray
    friction_bp: float
    timing_variance_bp2: float
    optimality_gap: float


def _inputs(volumes, halfspreads, participation):
    v, p = _array(volumes, "volumes"), _array(halfspreads, "half spreads")
    if (v.ndim != 1 or not len(v) or p.shape != v.shape or min(v) <= 0 or min(p) < 0
            or not 0 < _real(participation, "participation") <= 1):
        raise ValueError("Invalid forecast volumes, spreads or participation")
    return v, p


def schedule(*, quantity, volumes, halfspreads, slope_bp, volatility_bp, risk, participation):
    """Convex child allocation with linear temporary impact and post-trade inventory risk."""
    from scipy.optimize import minimize

    v, p = _inputs(volumes, halfspreads, participation)
    vol = _array(volatility_bp, "increment volatility")
    n = len(v)
    if (vol.shape != v.shape or min(vol) < 0 or _real(quantity, "shares") <= 0
            or _real(risk, "risk aversion") < 0 or _real(slope_bp, "impact") < 0
            or participation*v.sum() < quantity):
        raise ValueError("Invalid or infeasible execution")
    cap = np.minimum(1., participation*v/quantity)
    impact = slope_bp*quantity/v
    # The last increment follows full execution. Remove its zero exposure
    # and the unavoidable spread level before scaling the solver's objective.
    variance_cost = np.r_[risk*vol[:-1]**2, 0.]
    spread = p-p.min()
    scale = max(1., spread.max(), (impact*cap).max(), variance_cost.sum())

    def objective(x):
        remaining = 1. - np.cumsum(x)
        risk_cost = variance_cost*remaining
        cost = (spread+impact*x) @ x + risk_cost @ remaining
        gradient = spread + 2*impact*x - 2*np.cumsum(risk_cost[::-1])[::-1]
        return cost/scale, gradient/scale

    fit = minimize(objective, v/v.sum(), method="SLSQP", jac=True, bounds=list(zip(np.zeros(n), cap)),
                   constraints=dict(type="eq", fun=lambda x: x.sum()-1, jac=lambda x: np.ones(n)),
                   options={"ftol": 1e-15, "maxiter": 1000})
    x = fit.x

    def audit(fractions):
        # Recompute inventory from *future* trades. Each trade contributes
        # risk to every preceding bucket. Keep the gap in the original bp.
        remaining = np.cumsum(fractions[:0:-1])[::-1]
        exposure = vol[:-1]*remaining
        gradient = p + 2*impact*fractions + 2*risk*np.r_[0., np.cumsum(vol[:-1]*exposure)]
        order = gradient.argsort()
        cheapest = np.diff(np.r_[0., np.minimum(1., cap[order].cumsum())])
        gap = (gradient[order]-gradient.min()) @ (fractions[order]-cheapest)
        return float(gap), float(exposure @ exposure)

    gap, variance = audit(x)
    free = (x > 1e-9) & (x < cap-1e-9)
    if fit.success and abs(gap) > 1e-9 and free.sum() > 1:
        # Refine the candidate on its current face. The (i,j) inventory
        # curvature sums risk charges from max(i,j) to the last bucket.
        tail = np.cumsum(variance_cost[::-1])[::-1][free]
        hessian = 2*(np.diag(impact[free])+np.minimum.outer(tail, tail))/scale
        ones = np.ones((free.sum(), 1))
        kkt = np.block([[hessian, ones], [ones.T, np.zeros((1, 1))]])
        rhs = np.r_[-objective(x)[1][free], 1.-x.sum()]
        candidate = x.copy()
        candidate[free] += np.linalg.lstsq(kkt, rhs, rcond=None)[0][:-1]
        if candidate.min() >= -1e-12 and np.all(candidate <= cap+1e-12):
            candidate = np.clip(candidate, 0., cap)
            new_gap, new_variance = audit(candidate)
            if abs(new_gap) < abs(gap) and abs(candidate.sum()-1.) <= 1e-9:
                x, gap, variance = candidate, new_gap, new_variance
    if (not fit.success or not abs(gap) < 1e-5 or abs(x.sum()-1) > 1e-9
            or np.any(x > cap + 1e-10) or x.min() < -1e-10):
        raise ArithmeticError("Execution schedule failed independent optimality check")
    return Schedule(quantity*x, float(x@(p+impact*x)), variance, gap)


def capacity_band(fit: Impact, *, fractions, volumes, halfspreads, participation, max_cost_bp,
                  borrow_limit=None):
    """Conditional continuous quantity limits at fixed schedule and fixed forecast volumes."""
    v, p = _inputs(volumes, halfspreads, participation)
    x = _array(fractions, "schedule")
    if (x.shape != v.shape or min(x) < 0 or abs(x.sum()-1.) > 1e-9
            or _real(max_cost_bp, "budget") < 0 or fit.slope_bp <= 0 or not np.all(fit.bootstrap > 0)):
        raise ValueError("Positive impact and a fully allocated schedule required")
    limit = participation * np.min(v[x > 0]/x[x > 0])
    if borrow_limit is not None:
        if _real(borrow_limit, "borrow cap") < 0:
            raise ValueError("Invalid borrow limit")
        limit = min(limit, borrow_limit)
    distance = max(max_cost_bp - x@p, 0.) / np.sum(x*x/v)
    boot = np.minimum(limit, distance/fit.bootstrap)
    return dict(quantity=float(min(limit, distance/fit.slope_bp)),
                low=float(np.quantile(boot, .025)), high=float(np.quantile(boot, .975)))


def shortfall(*, side, quantity, decision, arrival, deadline, fills):
    """Reconcile signed USD costs for one parent. Each benchmark is (timestamp, price).

    Supply one unique child receipt as (id, time, shares, price, midpoint, fee).
    Prices and total fees are exact decimal strings, integers or Decimal.
    """
    if side not in ("buy", "sell") or type(quantity) is not int or quantity <= 0:
        raise ValueError("Expected a positive whole-share parent")
    sign = 1 if side == "buy" else -1
    (d, start), (a, entry), (h, mark) = [(instant(t), price(p)) for t, p in (decision, arrival, deadline)]
    if not d <= a <= h:
        raise ValueError("Invalid benchmark chronology")
    costs = dict.fromkeys(["delay", "timing", "execution", "fees", "opportunity"], Decimal(0))
    cash, filled, seen = Decimal(0), 0, set()
    for key, time, shares, execution, midpoint, fee in fills:
        if (not isinstance(key, str) or not key or key in seen or not a <= instant(time) <= h or
                type(shares) is not int or shares <= 0 or shares + filled > quantity):
            raise ValueError("Invalid or duplicated fill")
        seen.add(key)
        value, mid, charge = price(execution), price(midpoint), price(fee, allow_zero=True)
        filled += shares
        cash -= sign * value*shares + charge
        costs["delay"] += sign*(entry-start)*shares
        costs["timing"] += sign*(mid-entry)*shares
        costs["execution"] += sign*(value-mid)*shares
        costs["fees"] += charge
    costs["opportunity"] = sign*(quantity-filled)*(mark-start)
    actual = cash + sign*filled*mark
    paper = sign*quantity*(mark-start)
    if paper-actual != sum(costs.values()):
        raise ArithmeticError("Implementation shortfall mismatch")
    return dict(**costs, filled=filled, total=paper-actual, paper_pnl=paper, actual_pnl=actual)
