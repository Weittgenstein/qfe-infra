"""Conditional reverse valuation and physical return distributions with dated labels."""
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from ..datasets.models import instant
from ..numeric import finite_array as _array, finite_real as _real
from .valuation import dcf, stable_value


def implied_margins(enterprise_value, revenue, *, rates, growth, ronic, periods=(1,), tax=.25):
    """Break-even EBIT margins at each assumed WACC, growth rate, RONIC and duration.

    Beginning sales are revenue. Sales and NOPAT grow at g through year N+1.
    Reinvest g/RONIC in each of years 1..N. From N+1 onward maintain level NOPAT.
    """
    value = _real(enterprise_value, "enterprise value")
    sales = _real(revenue, "sales")
    tau = _real(tax, "tax")
    if min(value, sales) <= 0 or not 0 <= tau < 1:
        raise ValueError("Expected positive enterprise value, sales and valid tax")
    rows = []
    for rate, g, r, n in product(rates, growth, ronic, periods):
        w, g, r = (_real(x, "annual rate") for x in (rate, g, r))
        if w <= 0 or r <= 0 or not 0 <= g <= r or type(n) is not int or not 1 <= n <= 200:
            raise ValueError("Invalid cost of capital, growth, reinvestment or duration")
        earnings = sales*(1-tau)
        flows = [earnings*(1+g)**t*(1-g/r) for t in range(1, n+1)]
        terminal = stable_value(earnings*(1+g)**(n+1), w, 0, r)
        margin = value/dcf(flows, w, terminal_value=terminal)
        # Reprice independently by the finite geometric series, including g == w.
        ratio = (1+g)/(1+w)
        annuity = n if ratio == 1 else -np.expm1(n*np.log(ratio))/(1-ratio)
        price = margin*earnings*(ratio*annuity*(1-g/r) + ratio**n*(1+g)/w)
        if not np.isclose(price, value, rtol=1e-10, atol=1e-8):
            raise ValueError("Implied price failed replication")
        rows.append(dict(rate=w, growth=g, ronic=r, periods=n, margin=margin,
                         feasible=bool(0 <= margin <= 1), error=float(price-value)))
    if not rows:
        raise ValueError("Empty assumption grid")
    return rows


@dataclass(frozen=True)
class Sample:
    """One cross-section in fixed asset order. Returns are simple, entry to exit."""

    origin: pd.Timestamp
    entry: pd.Timestamp
    exit: pd.Timestamp
    available_at: pd.Timestamp
    features: tuple
    returns: tuple

    def __post_init__(self):
        for name in ("origin", "entry", "exit", "available_at"):
            object.__setattr__(self, name, instant(getattr(self, name)))
        if not self.origin < self.entry < self.exit <= self.available_at:
            raise ValueError("Invalid return chronology")
        x, y = _array(self.features, "features"), _array(self.returns, "returns")
        if x.ndim != 2 or not x.size or y.shape != (len(x),) or np.min(y) < -1:
            raise ValueError("Expected one return per asset")
        object.__setattr__(self, "features", tuple(map(tuple, x.tolist())))
        object.__setattr__(self, "returns", tuple(y.tolist()))


def _ridge(x, y, forecast, penalty):
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1.
    z = (x-center)/scale
    beta = np.linalg.solve(z.T @ z + penalty*np.eye(x.shape[1]), z.T @ (y-y.mean()))
    return y.mean() + (forecast-center)/scale @ beta


def predict(samples, features, *, as_of, methods, minimum=8, draws=64, penalty=4., seed=37):
    """Pooled ridge models or optional CART on specified columns, paired date bootstrap.

    Each draw refits one specification and adds a whole residual vector from a
    date outside that fit. All specifications face the same date draws.
    """
    now = instant(as_of)
    rows = sorted((s for s in samples if s.available_at <= now), key=lambda s: s.origin)
    current = _array(features, "current features")
    if current.ndim != 2 or not current.size or len(set(r.origin for r in rows)) != len(rows):
        raise ValueError("Require unique forecast dates and a nonempty asset panel")
    if any(np.shape(s.features) != current.shape for s in rows):
        raise ValueError("Inconsistent asset or feature dimensions")
    if (type(minimum) is not int or minimum < 3 or type(draws) is not int or draws < 2
            or _real(penalty, "penalty") <= 0 or not methods or "ensemble" in methods):
        raise ValueError("Invalid forecast design")
    for name, cols in methods.items():
        if (not isinstance(name, str) or not cols or len(set(cols)) != len(cols)
                or any(type(j) is not int or not 0 <= j < current.shape[1] for j in cols)):
            raise ValueError("Invalid feature selection")
    n = len(rows)
    if n < minimum:
        return None
    x = np.array([s.features for s in rows])
    y = np.array([s.returns for s in rows])
    rng = np.random.default_rng(seed)
    # Withhold a whole date before resampling. This keeps cross-asset residual dependence.
    held = rng.integers(n, size=draws)
    indices = rng.integers(n-1, size=(draws, n-1))
    indices += indices >= held[:, None]
    paths = {}
    for name, cols in methods.items():
        forecasts = []
        for i, train in zip(held, indices):
            design = x[train][:, :, cols].reshape(-1, len(cols))
            target = y[train].ravel()
            test = np.vstack((current, x[i]))[:, cols]
            if name == "tree":
                from sklearn.tree import DecisionTreeRegressor

                model = DecisionTreeRegressor(max_depth=3, min_samples_leaf=3, random_state=seed)
                fitted = model.fit(design, target).predict(test)
            else:
                fitted = _ridge(design, target, test, penalty)
            estimate, reference = np.split(fitted, 2)
            forecasts.append(np.maximum(-1., estimate + y[i] - reference))
        paths[name] = np.stack(forecasts)
    paths["ensemble"] = np.concatenate(list(paths.values()))
    return dict(dates=n, last_label=max(s.available_at for s in rows).isoformat(), scenarios=paths)


def evaluate(paths, realized, *, tail=.1):
    """Marginal CRPS, coverage and equally weighted portfolio expected shortfall."""
    p, y = _array(paths, "scenarios"), _array(realized, "realized")
    if (p.ndim != 2 or not p.size or p.shape[1:] != y.shape or min(p.min(), y.min()) < -1
            or not 0 < _real(tail, "tail") < .5):
        raise ValueError("Invalid return distribution")
    rank = np.arange(1, len(p)+1)
    spread = (2*rank-len(p)-1) @ np.sort(p, axis=0)/len(p)**2
    low, high = np.quantile(p, [tail, 1-tail], axis=0)
    weights = np.clip(len(p)*tail-rank+1., 0, 1)/(len(p)*tail)
    return dict(mae=float(abs(p.mean(axis=0)-y).mean()),
                crps=float((abs(p-y).mean(axis=0)-spread).mean()),
                coverage=float(np.mean((low <= y) & (y <= high))),
                es=float(-weights @ np.sort(p.mean(axis=1))))
