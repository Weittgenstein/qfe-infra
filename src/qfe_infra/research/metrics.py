"""Daily cross-sectional diagnostics. Preserve missing labels and tied scores."""

import numpy as np
import pandas as pd


def _daily(frame):
    return frame.groupby(level="datetime", sort=False)


def _long(tables):
    first = next(iter(tables.values()))
    idx = pd.MultiIndex.from_product([first.index, first.columns], names=["datetime", "factor"])
    return pd.DataFrame({k: v.to_numpy().ravel() for k, v in tables.items()}, index=idx)


def _corr(x, y, minimum, rank=False):
    valid = x.notna() & y.notna()
    left, right = x.where(valid), y.where(valid)
    if rank:
        left, right = _daily(left).rank(), _daily(right).rank()
    a = left - _daily(left).transform("mean")
    b = right - _daily(right).transform("mean")
    norm = np.sqrt(_daily(a ** 2).sum() * _daily(b ** 2).sum())
    return (_daily(a * b).sum() / norm.where(norm > 0)).clip(-1, 1).where(
        _daily(valid).sum() >= minimum)


def _groups(values, groups):
    count = _daily(values).transform("count")
    percentile = (_daily(values).rank() - 0.5) / count
    return (np.floor(percentile * groups) + 1).where(count >= groups)


def _validate(values, groups, minimum):
    if (list(values.index.names) != ["datetime", "symbol"] or not values.index.is_unique
            or not values.columns.is_unique or values.empty):
        raise ValueError("Expected nonempty unique (datetime, symbol) rows and factor names")
    if type(groups) is not int or groups < 2 or type(minimum) is not int or minimum < 2:
        raise ValueError("groups and minimum must be integers of at least two")
    if np.isinf(values.to_numpy(dtype=float)).any():
        raise ValueError("Infinite factor values")


def daily_metrics(values, forward, *, groups=5, minimum=5):
    """Pearson IC, Spearman IC and equal-weight group returns for one horizon."""
    _validate(values, groups, minimum)
    if not isinstance(forward, pd.Series) or not forward.index.equals(values.index):
        raise ValueError("Forward return index must exactly match factors")
    if np.isinf(forward.to_numpy(dtype=float)).any():
        raise ValueError("Infinite forward returns")
    y = pd.DataFrame(np.broadcast_to(forward.to_numpy()[:, None], values.shape),
                     index=values.index, columns=values.columns)
    tables = dict(available=_daily(values).count(), paired=_daily(values.where(y.notna())).count(),
                  ic=_corr(values, y, minimum), rank_ic=_corr(values, y, minimum, rank=True))
    # Form portfolios without inspecting the availability of future returns.
    bucket = _groups(values, groups)
    for q in range(1, groups + 1):
        selected = bucket.eq(q)
        returns = _daily(y.where(selected))
        tables[f"Q{q}"] = returns.mean().where(returns.count() == _daily(selected).sum())
    tables["spread"] = tables[f"Q{groups}"] - tables["Q1"]
    return _long(tables)


def stability(values, *, groups=5, minimum=5):
    """Adjacent-session rank persistence and one-way turnover of equal-weight targets."""
    _validate(values, groups, minimum)
    dates = values.index.get_level_values("datetime").unique().sort_values()
    symbols = values.index.get_level_values("symbol").unique()
    grid = pd.MultiIndex.from_product([dates, symbols])
    x = values.reindex(grid)
    previous = x.shift(len(symbols))
    tables = {"rank_persistence": _corr(x, previous, minimum, rank=True)}
    bucket = _groups(x, groups)
    for q in (1, groups):
        selected = bucket.eq(q)
        count = _daily(selected).transform("sum")
        weights = selected / count.where(count > 0)
        changes = weights.diff(len(symbols)).abs()
        tables[f"turnover_Q{q}"] = _daily(changes).sum(min_count=1) / 2
    return _long(tables)


def summarize(daily):
    """Nonannualized ICIR. Overlapping horizons are descriptive, not independent trials."""
    by = daily.groupby(level="factor", sort=False)
    means = by.mean()
    out = means.drop(columns=["available", "paired"])
    out["coverage"] = by.paired.sum() / by.available.sum().replace(0, np.nan)
    for key in ("ic", "rank_ic"):
        std = by[key].std(ddof=1)
        out[key + "_days"] = by[key].count()
        out[key + "ir"] = means[key] / std.where(std > 1e-12)
        positive = daily[key].gt(0).where(daily[key].notna()).astype(float)
        out[key + "_positive"] = positive.groupby(level="factor").mean()
    out["spread_days"] = by.spread.count()
    return out
