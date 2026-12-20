"""Single-period panels with an explicit asset and time split."""
import pandas as pd

from ..econometrics.timeseries import _prefix
from ..universe.membership import session_label


def _sample(returns, factors, as_of):
    for frame in (returns, factors):
        if (not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex)
                or str(frame.index.tz) != "UTC" or not frame.index.equals(frame.index.normalize())):
            raise ValueError("Expected wide DataFrames on UTC-midnight sessions")
    if "const" in factors:
        raise ValueError("Factor name 'const' is reserved for the intercept")
    end = None if as_of is None else session_label(as_of)
    r, f = _prefix(returns, end), _prefix(factors, end)
    if not r.index.equals(f.index):
        raise ValueError("Expected aligned return and factor sessions")
    return r, f


def _partition(r, f, train_end, holdout):
    cutoff = session_label(train_end)
    if cutoff not in r.index:
        raise ValueError("Training cutoff must be an observed session")
    split = r.index.get_loc(cutoff) + 1
    if isinstance(holdout, str):
        raise ValueError("Pass a collection of held-out symbols")
    held = tuple(holdout)
    if not held or len(set(held)) != len(held) or not set(held).issubset(r.columns):
        raise ValueError("Expected distinct held-out symbols present in the panel")
    if set(held).intersection(f.columns):
        raise ValueError("Held-out assets cannot be benchmark factors")
    if len(held) == r.shape[1] or split == len(r):
        raise ValueError("Need training assets and subsequent observations")
    return split, held
