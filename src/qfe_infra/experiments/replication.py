"""LLM16 independent reference for the sealed, complete nine-stock synthetic experiment."""
import numpy as np
import pandas as pd


def _prefix(panel, end):
    close = panel.history("close", as_of=end)
    days = close.index
    if (not isinstance(days, pd.DatetimeIndex) or str(days.tz) != "UTC"
            or not days.equals(days.normalize()) or not days.is_monotonic_increasing
            or days.has_duplicates or days.empty or days[-1] != end
            or len(close.columns) != 9 or not close.columns.is_unique):
        raise ValueError("Expected nine stocks on ordered UTC session dates through validation")

    def field(name):
        frame = panel.history(name, as_of=end)
        if not frame.index.equals(days) or not frame.columns.equals(close.columns):
            raise ValueError("Inconsistent reference panel axes")
        return frame.to_numpy()

    for name in ("eligible", "observed", "tradable"):
        mask = field(name)
        if mask.dtype.kind != "b" or not mask.all():
            raise ValueError("Replication requires the complete tradable cross-section")
    if not (field("div_cash") == 0).all() or not (field("split_factor") == 1).all():
        raise ValueError("Replication excludes corporate actions")
    prices = close.to_numpy(), field("open")
    if any(p.dtype.kind not in "iuf" or not np.isfinite(p).all() or (p <= 0).any() for p in prices):
        raise ValueError("Expected finite positive prices")
    return days.rename("datetime"), *(p.astype(float, copy=False) for p in prices)


def _scores(values):
    # Wins minus losses is twice the centered midrank, including exact ties.
    left, right = values[:, :, None], values[:, None, :]
    return (left > right).sum(axis=2) - (left < right).sum(axis=2)


def independent(panel, *, window: int, direction: int, train_end, validation_end):
    """Rebuild finite-IC dates from raw prices. Stop on the first insufficient split.

    The caller checks the fixed rank-only, one-session protocol and sealed prefix.
    Each close signal uses the two following opens. No holdout calendar is needed.
    """
    if (type(window) is not int or window not in (1, 2, 5, 10, 15, 20)
            or type(direction) is not int or direction not in (-1, 1)):
        raise ValueError("Unsupported replication candidate")
    train, end = (pd.to_datetime(d, utc=True) for d in (train_end, validation_end))
    if (not isinstance(train, pd.Timestamp) or not isinstance(end, pd.Timestamp)
            or not train < end or train != train.normalize() or end != end.normalize()):
        raise ValueError("Expected ordered split boundaries")
    days, close, opening = _prefix(panel, end)
    if train not in days:
        raise ValueError("Expected a training session")
    cut = days.get_loc(train)
    tables = {}
    counts = dict(train_days=0, validation_days=0)
    # Signal t matures at t+2. The two dates after the training close are embargoed.
    for split, first, last in (("train", 0, cut), ("validation", cut + 3, len(days) - 1)):
        t = np.arange(max(first, window), last - 1)
        signal = direction * (close[t] / close[t-window] - 1)
        realized = opening[t+2] / opening[t+1] - 1
        if not np.isfinite(signal).all() or not np.isfinite(realized).all():
            raise ValueError("Unrepresentable price change")
        x, y = _scores(signal), _scores(realized)
        norm = np.sqrt((x*x).sum(axis=1) * (y*y).sum(axis=1))
        valid = norm > 0
        ic = (x*y).sum(axis=1)[valid] / norm[valid]
        # For nine names the top third starts at midrank 6.5, or score +3.
        # A top tie can leave the third bucket empty even with a defined IC.
        top = x >= 3
        n = top.sum(axis=1)
        gross = np.divide((realized * top).sum(axis=1), n, out=np.full(len(t), np.nan), where=n > 0)
        dates = t[valid]
        tables[split] = pd.DataFrame(dict(rank_ic=ic, net_top=gross[valid] - .001,
                                          maturity=days[dates+2]), index=days[dates])
        counts[split+"_days"] = len(dates)
        if len(dates) < 20:
            break
    status = "succeeded" if min(counts.values()) >= 20 else "failed"
    return dict(status=status, **counts, daily=pd.concat(tables, names=["split"]))
