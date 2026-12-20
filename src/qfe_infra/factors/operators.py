"""Causal operators on date-by-symbol DataFrames. Windows include the current close."""

from math import isfinite

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_float_dtype, is_integer_dtype


def _window(n, minimum=1):
    if type(n) is not int or n < minimum:
        raise ValueError(f"Expected an integer window of at least {minimum}")
    return n


def _matrix(x):
    if not isinstance(x, pd.DataFrame):
        raise TypeError("Expected a date-by-symbol DataFrame")
    if not x.index.is_monotonic_increasing or not x.index.is_unique or not x.columns.is_unique:
        raise ValueError("Expected increasing unique dates and unique symbols")
    if not all(is_float_dtype(t) or is_integer_dtype(t) for t in x.dtypes):
        raise TypeError("Expected real numeric values")
    x = x.astype(float) if not all(t == np.dtype(float) for t in x.dtypes) else x
    if np.isinf(x.to_numpy()).any():
        raise ValueError("Infinite input values")
    return x


def _aligned(x, y):
    if not isinstance(y, pd.DataFrame) or not x.index.equals(y.index) or not x.columns.equals(y.columns):
        raise ValueError("Expected matching dates and symbols in the same order")


def delay(x, n=1):
    return _matrix(x).shift(_window(n))


def delta(x, n=1):
    return _matrix(x).diff(_window(n))


def returns(x, n=1):
    """Simple endpoint change. For corporate actions use compound_returns on panel returns."""
    x = _matrix(x)
    prior = x.shift(_window(n))
    return x / prior.where(prior != 0) - 1


def compound_returns(x, n):
    """Compound a full window of daily growth rates with strictly positive gross returns."""
    x = _matrix(x)
    return np.expm1(np.log1p(x.where(x > -1)).rolling(_window(n)).sum())


def ts_sum(x, n):
    return _matrix(x).rolling(_window(n)).sum()


def ts_mean(x, n):
    return _matrix(x).rolling(_window(n)).mean()


def ts_std(x, n):
    return _matrix(x).rolling(_window(n, 2)).std(ddof=1)


def ts_min(x, n):
    return _matrix(x).rolling(_window(n)).min()


def ts_max(x, n):
    return _matrix(x).rolling(_window(n)).max()


def ts_argmax(x, n):
    """Sessions since the most recent maximum, zero for today."""
    return _matrix(x).rolling(_window(n)).apply(lambda a: a[::-1].argmax(), raw=True)


def ts_rank(x, n):
    """Current observation's ascending percentile rank within its trailing window."""
    return _matrix(x).rolling(_window(n)).rank(method="average", pct=True)


def _population(x, eligible):
    x = _matrix(x)
    if eligible is None:
        return x
    _aligned(x, eligible)
    if not all(is_bool_dtype(t) for t in eligible.dtypes):
        raise TypeError("Expected a boolean eligibility mask")
    return x.where(eligible.fillna(False))


def rank(x, *, eligible=None):
    """Ascending percentile by date, excluding missing and masked values."""
    return _population(x, eligible).rank(axis=1, method="average", pct=True)


def zscore(x, *, eligible=None):
    x = _population(x, eligible)
    std = x.std(axis=1, ddof=1)
    return x.sub(x.mean(axis=1), axis=0).div(std.where(std > 0), axis=0)


def ts_zscore(x, n):
    x = _matrix(x)
    rolling = x.rolling(_window(n, 2))
    std = rolling.std(ddof=1)
    return (x - rolling.mean()) / std.where(std > 0)


def _pair_stat(x, y, n, *, normalize):
    x, y = _matrix(x), _matrix(y)
    _aligned(x, y)
    _window(n, 2)
    out = np.full(x.shape, np.nan)
    if len(x) >= n:
        # Center within each window. E[XY] - E[X]E[Y] loses small changes
        # when both series have large levels (e.g. daily share volume).
        windows = np.lib.stride_tricks.sliding_window_view
        left = windows(x.to_numpy(), n, axis=0)
        right = windows(y.to_numpy(), n, axis=0)
        # Bound temporary memory for long histories and wide stock lists.
        batch = max(1, 500_000 // max(1, n * len(x.columns)))
        for start in range(0, len(left), batch):
            stop = min(start + batch, len(left))
            a = left[start:stop] - left[start:stop, :, :1]
            b = right[start:stop] - right[start:stop, :, :1]
            a -= a.mean(axis=-1, keepdims=True)
            b -= b.mean(axis=-1, keepdims=True)
            cross = (a * b).sum(axis=-1)
            if normalize:
                norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    values = np.clip(cross / norm, -1, 1)
            else:
                values = cross / (n - 1)
            out[start + n - 1:stop + n - 1] = values
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def correlation(x, y, n):
    return _pair_stat(x, y, n, normalize=True)


def covariance(x, y, n):
    return _pair_stat(x, y, n, normalize=False)


def decay_linear(x, n):
    """Linear weighted mean, weighting the oldest value 1 and the latest n."""
    weights = np.arange(1, _window(n) + 1, dtype=float)
    weights /= weights.sum()
    return _matrix(x).rolling(n).apply(np.dot, raw=True, args=(weights,))


def ema(x, n):
    """Recursive span-n mean initialized at the first value and reset on each gap."""
    x = _matrix(x)
    alpha = 2.0 / (_window(n) + 1)
    values = x.to_numpy()
    state = np.zeros(len(x.columns))
    count = np.zeros(len(x.columns), dtype=int)
    out = np.full(values.shape, np.nan)
    for i, row in enumerate(values):
        count = np.where(np.isnan(row), 0, count + 1)
        state = np.where(count <= 1, row, alpha * row + (1 - alpha) * state)
        out[i] = np.where(count >= n, state, np.nan)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def log(x):
    x = _matrix(x)
    return np.log(x.where(x > 0))


def sign(x):
    return np.sign(_matrix(x))


def signed_power(x, exponent):
    if type(exponent) not in (int, float) or not isfinite(exponent):
        raise ValueError("Expected a finite real exponent")
    x = _matrix(x)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        result = np.sign(x) * x.abs().pow(exponent)
    return result.where(np.isfinite(result))
