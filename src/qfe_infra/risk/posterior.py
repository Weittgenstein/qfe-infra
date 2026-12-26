"""Return risk and mean uncertainty on labeled, dated data."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..datasets.models import instant
from ..numeric import finite_real as _real
from .attribution import aligned
from .estimate import covariance_array


def _names(index):
    if not index.is_unique or index.hasnans or len(index) == 0:
        raise ValueError("Expected distinct, nonempty axes")


def _window(returns, known, as_of, minimum, periods):
    if not isinstance(returns, pd.DataFrame) or not isinstance(known, pd.Series):
        raise ValueError("Expected returns and a joint availability clock")
    _names(returns.columns)
    _names(returns.index)
    if not returns.index.equals(known.index) or type(minimum) is not int or minimum < 2:
        raise ValueError("Expected an aligned clock and a minimum of at least two observations")
    if _real(periods, "periods") <= 0:
        raise ValueError("Expected positive annualization")
    dates = pd.DatetimeIndex([instant(t) for t in returns.index])
    release = pd.DatetimeIndex([instant(t) for t in known])
    if not dates.is_monotonic_increasing or not dates.is_unique or (release < dates).any():
        raise ValueError("Invalid period ends or availability")
    frame = returns.loc[release <= instant(as_of)]
    if len(frame) < minimum or np.isinf(frame.to_numpy(dtype=float)).any():
        raise ValueError("Insufficient or invalid return history")
    return frame


def shrink_covariance(returns, *, known, as_of, minimum=30, periods=252):
    """Ledoit-Wolf scaled-identity shrinkage on complete visible rows."""
    from sklearn.covariance import LedoitWolf

    sample = _window(returns, known, as_of, minimum, periods).dropna()
    if len(sample) < minimum:
        raise ValueError("Insufficient common observations")
    fit = LedoitWolf(store_precision=False).fit(sample.to_numpy(dtype=float))
    cov = pd.DataFrame(periods * fit.covariance_, index=sample.columns, columns=sample.columns)
    return cov, float(fit.shrinkage_), len(sample)


@dataclass(frozen=True)
class FactorRisk:
    covariance: pd.DataFrame
    exposures: pd.DataFrame
    residual_variance: pd.Series
    factor_covariance: pd.DataFrame
    observations: pd.Series


def factor_risk(returns, factors, *, known, as_of, minimum=30, periods=252):
    """Estimate each beta on available pairs. Assume orthogonal residual risks."""
    sample = _window(returns, known, as_of, minimum, periods)
    if not isinstance(factors, pd.DataFrame) or not factors.index.equals(returns.index):
        raise ValueError("Expected aligned factors")
    _names(factors.columns)
    data = factors.loc[sample.index].to_numpy(dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("Visible factors must be complete")
    x = np.column_stack([np.ones(len(data)), data])
    required = max(minimum, x.shape[1]+1)
    counts = sample.count()
    if (counts < required).any():
        raise ValueError("Insufficient observations for an asset")
    rows, variances = [], []
    for column in sample:
        y = sample[column].to_numpy(dtype=float)
        mask = np.isfinite(y)
        beta, _, rank, _ = np.linalg.lstsq(x[mask], y[mask], rcond=None)
        if rank < x.shape[1]:
            raise ValueError("Rank-deficient factor design")
        residual = y[mask] - x[mask] @ beta
        variances.append(periods * (residual @ residual) / (mask.sum()-rank))
        rows.append(beta[1:])
    b = pd.DataFrame(rows, index=sample.columns, columns=factors.columns)
    fcov = pd.DataFrame(np.atleast_2d(np.cov(data.T))*periods,
                        index=factors.columns, columns=factors.columns)
    specific = pd.Series(variances, index=sample.columns)
    return FactorRisk(b @ fcov @ b.T + np.diag(variances), b, specific, fcov, counts)


@dataclass(frozen=True)
class Posterior:
    equilibrium: pd.Series
    excess_mean: pd.Series
    mean_covariance: pd.DataFrame
    predictive_covariance: pd.DataFrame


def black_litterman(covariance, *, market, risk_aversion, tau, views, targets, noise):
    """Normal prior tau * Sigma and independent Gaussian view error with full covariance."""
    sigma = covariance_array(covariance)
    omega = covariance_array(noise)
    names = covariance.index
    if (not isinstance(views, pd.DataFrame) or not views.columns.equals(names)
            or not views.index.equals(noise.index)):
        raise ValueError("Align the view matrix with assets and view noise")
    p = views.to_numpy(dtype=float)
    w = aligned(market, names, "market", weights=True)
    q = aligned(targets, views.index, "targets")
    if (not np.isfinite(p).all() or np.any((p == 0).all(axis=1))
            or np.linalg.eigvalsh(omega)[0] <= 0 or abs(w.sum()-1) > 1e-10
            or _real(risk_aversion, "risk aversion") <= 0 or _real(tau, "tau") <= 0):
        raise ValueError("Invalid market, view exposure, uncertainty or prior")
    prior = risk_aversion * (sigma @ w)
    v = tau * sigma
    gain = np.linalg.solve(p @ v @ p.T + omega, p @ v).T
    mean = prior + gain @ (q-p@prior)
    # Joseph form preserves positive semidefiniteness for very precise views.
    remainder = np.eye(len(w)) - gain @ p
    error = remainder @ v @ remainder.T + gain @ omega @ gain.T
    uncertainty = pd.DataFrame(error, index=names, columns=names)
    return Posterior(pd.Series(prior, names), pd.Series(mean, names),
                     uncertainty, covariance + uncertainty)
