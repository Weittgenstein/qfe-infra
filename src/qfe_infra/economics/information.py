"""Learning from order signs under a fixed but unobserved binary payoff."""
from math import exp, isfinite, log, log1p

import pandas as pd

from ..fundamentals.statements import _instant


def _probability(log_odds):
    tail = exp(-abs(log_odds))
    return (1 if log_odds >= 0 else tail) / (1 + tail)


def adverse_selection(signs, *, low, high, prior, informed, as_of):
    """Competitive bid and ask conditional on a sell or buy. No inventory or execution."""
    if (not all(isfinite(v) for v in (low, high, prior, informed))
            or not low < high or not 0 < prior < 1 or not 0 <= informed < 1):
        raise ValueError("Expected ordered payoffs, interior prior and informed fraction in [0,1)")
    if (not isinstance(signs, pd.Series) or not isinstance(signs.index, pd.DatetimeIndex)
            or signs.index.tz is None or not signs.index.is_monotonic_increasing
            or not signs.index.is_unique):
        raise ValueError("Expected strictly ordered timezone-aware trade observations")
    signs = signs.tz_convert("UTC").loc[:_instant(as_of)]
    if signs.empty or signs.dtype.kind not in "iuf" or not signs.isin([-1, 1]).all():
        raise ValueError("Supply observed sell (-1) and buy (+1) signs")
    odds = log(prior) - log1p(-prior)
    step = log1p(informed) - log1p(-informed)
    path = []
    for sign in signs:
        p = _probability(odds)
        bid = low + (high - low) * _probability(odds - step)
        ask = low + (high - low) * _probability(odds + step)
        odds += sign * step
        path.append(dict(prior=p, value=low + (high - low) * p, bid=bid, ask=ask, spread=ask-bid,
                         buy_probability=(1-informed)/2 + informed*p,
                         sign=sign, posterior=_probability(odds)))
    return pd.DataFrame(path, index=signs.index)
