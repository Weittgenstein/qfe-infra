"""Dependence-robust moments and paired out-of-sample loss comparisons."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .panel import _axes
from .regression import _bandwidth, _ordered, _series


def _bartlett(values, lags):
    """Centered long-run covariance per observation. Columns share a full calendar."""
    scores = values - values.mean(axis=0)
    meat = scores.T @ scores
    for h in range(1, lags + 1):
        cross = scores[h:].T @ scores[:-h]
        meat += (1 - h / (lags + 1)) * (cross + cross.T)
    return meat / len(scores)


def diebold_mariano(actual, first, second, *, horizon, lags=None, loss="squared", sessions=None):
    """Asymptotic two-sided DM test with Bartlett HAC on date-level loss differences."""
    actual, first, second = map(_series, (actual, first, second))
    if not actual.index.equals(first.index) or not actual.index.equals(second.index):
        raise ValueError("Require exactly paired forecast keys")
    if loss not in ("squared", "absolute"):
        raise ValueError("Expected squared or absolute loss")
    errors = pd.DataFrame({"first": actual - first, "second": actual - second})
    losses = errors.pow(2) if loss == "squared" else errors.abs()
    if isinstance(actual.index, pd.MultiIndex):
        _axes(actual.index)
        losses = losses.groupby(level=0).mean()
        if sessions is None:
            raise ValueError("Supply the complete evaluation sessions for panel forecasts")
    else:
        _ordered(actual.index)
    if sessions is not None and not losses.index.equals(pd.Index(sessions)):
        raise ValueError("Loss dates do not span the supplied evaluation sessions")
    n = len(losses)
    lag = _bandwidth(lags, horizon, n)
    d = (losses["first"] - losses["second"]).to_numpy()
    long_run = _bartlett(d[:, None], lag)[0, 0]
    if not np.isfinite(long_run) or long_run <= 0 or np.ptp(d) == 0:
        raise ValueError("Nonpositive or invalid long-run loss variance")
    se = np.sqrt(long_run / n)
    z = d.mean() / se
    return dict(sessions=n, observations=len(actual), loss=loss, horizon=horizon, lags=lag,
                first_loss=float(losses["first"].mean()), second_loss=float(losses["second"].mean()),
                difference=float(d.mean()), std_error=float(se), statistic=float(z),
                p_value=float(2 * norm.sf(abs(z))))


def block_mean_interval(values, *, block, draws=2000, seed=0, confidence=.95):
    """Circular block bootstrap percentile interval for one time-series mean."""
    values = _series(values)
    _ordered(values.index)
    n = len(values)
    if (type(block) is not int or not 1 <= block < n or type(draws) is not int
            or draws < 2 or not 0 < confidence < 1):
        raise ValueError("Invalid bootstrap block, draws or confidence")
    rng = np.random.default_rng(seed)
    offsets = np.arange(block)
    data = values.to_numpy()
    means = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(n, size=(n + block - 1) // block)
        indices = (starts[:, None] + offsets).ravel()[:n] % n
        means[i] = data[indices].mean()
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return dict(mean=float(data.mean()), lower=float(low), upper=float(high), confidence=confidence,
                nobs=n, block=block, draws=draws, seed=seed)
