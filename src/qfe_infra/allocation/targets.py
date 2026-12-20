"""Long-only portfolio targets at each observed close."""

from numbers import Real

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype, is_integer_dtype


def top_k_weights(scores, k, *, cash_reserve=0.0, max_weight=1.0):
    """Allocate equally across up to k finite scores, breaking ties by symbol.

    Represent every desired exit with a row. Absent rows remain unspecified.
    The unallocated fraction of each date's equity stays in cash.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    for name, value in (("cash_reserve", cash_reserve), ("max_weight", max_weight)):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a fraction between zero and one")
    if not isinstance(scores, pd.Series) or not isinstance(scores.index, pd.MultiIndex):
        raise TypeError("Expected a score Series indexed by (datetime, symbol)")
    index = scores.index
    if (list(index.names) != ["datetime", "symbol"] or not index.is_unique
            or index.to_frame(index=False).isna().any().any()):
        raise ValueError("Expected unique (datetime, symbol) rows without missing keys")
    if not (is_float_dtype(scores.dtype) or is_integer_dtype(scores.dtype)):
        raise TypeError("Scores must be real numbers")
    if np.isinf(scores.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("Infinite scores")

    ordered = scores.sort_index(level="symbol", sort_remaining=False)
    ranks = ordered.groupby(level="datetime", sort=False).rank(method="first", ascending=False)
    selected = ranks.le(k).fillna(False).reindex(index)
    count = selected.groupby(level="datetime", sort=False).transform("sum")
    weight = ((1 - cash_reserve) / count.clip(lower=1)).clip(upper=max_weight)
    targets = weight.where(selected, 0.0).astype(float).rename("target_weight")
    targets.attrs.update(scores.attrs)
    targets.attrs["allocation"] = dict(k=k, cash_reserve=cash_reserve, max_weight=max_weight)
    return targets
