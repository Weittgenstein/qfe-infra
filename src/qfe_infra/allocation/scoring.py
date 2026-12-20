"""Combine contemporaneous factor observations with fixed directions."""

from collections.abc import Mapping
from numbers import Real

import numpy as np
import pandas as pd

from ..factors import preprocess


def score_factors(values, *, weights=None, min_factors=1, eligible=None, scale="zscore"):
    """Return a score and active factor count per (datetime, symbol).

    Supply eligible rows or an aligned boolean mask. Use scale=None for
    previously transformed inputs. Missing observations earn no weight.
    """
    if weights is None:
        weights = dict.fromkeys(values.columns, 1.0)
    if not isinstance(weights, Mapping) or set(weights) != set(values.columns):
        raise ValueError("Weights must match the factor names exactly")
    if any(isinstance(w, bool) or not isinstance(w, Real) or not np.isfinite(w)
           for w in weights.values()):
        raise ValueError("Weights must be finite real numbers")
    coefficients = pd.Series(weights, dtype=float).reindex(values.columns)
    if type(min_factors) is not int or not 1 <= min_factors <= coefficients.ne(0).sum():
        raise ValueError("min_factors must be between one and the number of nonzero weights")
    if scale not in ("zscore", None):
        raise ValueError("Use scale='zscore' or None")

    factors = preprocess(values, eligible=eligible, clip=None, scale=scale)
    active = factors.notna() & coefficients.ne(0)
    count = active.sum(axis=1)
    # Rescale before summing so very large finite weights cannot overflow.
    available = active.mul(coefficients)
    relative = available.div(available.abs().max(axis=1).where(count > 0), axis=0)
    normalized = relative.div(relative.abs().sum(axis=1), axis=0)
    score = factors.mul(normalized).sum(axis=1).where(count >= min_factors)
    result = pd.DataFrame({"score": score, "factor_count": count}, index=values.index)
    result.attrs.update(values.attrs)
    result.attrs["scoring"] = dict(weights=coefficients.to_dict(), min_factors=min_factors,
                                   scale=scale, eligible=eligible is not None)
    return result
