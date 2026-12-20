"""Research-only forward labels. Never attach them to MarketPanel or FactorEngine."""

import numpy as np
import pandas as pd

from ..universe.membership import session_label


def forward_returns(panel, horizons=(1, 5, 20), *, as_of=None):
    """Gross open-to-open returns from t+1 to t+1+h, with cash dividends."""
    horizons = tuple(horizons)
    if (not horizons or any(type(h) is not int or h < 1 for h in horizons)
            or len(set(horizons)) != len(horizons)):
        raise ValueError("Expected distinct positive integer horizons")
    cutoff = panel.sessions[-1] if as_of is None else session_label(as_of)

    def field(name):
        return panel.history(name, as_of=cutoff)

    opens = field("open")
    eligible = field("eligible")
    trade = field("tradable")
    cash = field("div_cash")
    splits = field("split_factor")
    entry = opens.shift(-1)
    valid = eligible & trade.shift(-1, fill_value=False)
    shares = 1.0
    dividends = 0.0
    index = pd.MultiIndex.from_product([opens.index, opens.columns])
    out = pd.DataFrame(np.nan, index=index, columns=list(horizons))
    # Positions acquired at entry do not receive events on the entry date.
    # Event-day cash belongs to the shares held immediately before each split.
    for h in range(1, min(max(horizons) + 1, len(opens) - 1)):
        dividends = dividends + shares * cash.shift(-h - 1)
        shares = shares * splits.shift(-h - 1)
        if h in horizons:
            value = shares * opens.shift(-h - 1) + dividends
            executable = valid & trade.shift(-h - 1, fill_value=False)
            out[h] = (value / entry - 1).where(executable).to_numpy().ravel()
    out.columns.name = "horizon"
    return out


def chronological_split(sessions, *, train_end, validation_end, horizon, embargo=0):
    """Assign signal dates, excluding labels that would mature beyond each block."""
    if type(horizon) is not int or horizon <= 0 or type(embargo) is not int or embargo < 0:
        raise ValueError("Expected a positive horizon and nonnegative embargo in sessions")
    dates = pd.DatetimeIndex([session_label(d) for d in sessions], name="datetime")
    if not dates.is_monotonic_increasing or dates.has_duplicates:
        raise ValueError("Sessions must be strictly increasing")
    left, right = session_label(train_end), session_label(validation_end)
    if left >= right:
        raise ValueError("train_end must precede validation_end")
    a, b = dates.searchsorted([left, right], side="right")
    split = pd.Series("purged", index=dates, name="split")
    for label, start, stop in (("train", 0, a), ("validation", a + embargo, b),
                               ("test", b + embargo, len(dates))):
        last = stop - horizon - 1
        if start >= last:
            raise ValueError(f"Insufficient {label} sessions for horizon and embargo")
        split.iloc[start:last] = label
    return split
