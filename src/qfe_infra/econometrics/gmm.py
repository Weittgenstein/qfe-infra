"""Two-step GMM for linear, dated moment conditions."""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .evaluation import _bartlett
from .regression import _bandwidth
from .timeseries import _prefix


@dataclass
class LinearGMM:
    first_step: pd.Series
    params: pd.Series
    covariance: pd.DataFrame
    weight: pd.DataFrame
    moments: pd.DataFrame
    j_test: dict | None
    diagnostics: dict


def _positive_definite(matrix):
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < len(matrix):
        raise ValueError("Nonfinite or singular moment covariance")
    try:
        return np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Indefinite moment covariance") from exc


def linear_gmm(offset, loadings, *, lags=0, as_of=None):
    """Fit E[a_t - B_t θ] = 0. Supply one T × M loading frame per named parameter."""
    if (not isinstance(offset, pd.DataFrame) or not isinstance(loadings, Mapping)
            or not loadings or any(not isinstance(k, str) or not k for k in loadings)):
        raise ValueError("Expected an offset frame and named parameter loadings")
    a = _prefix(offset, as_of)
    n, count = a.shape
    if not len(loadings) <= count < n:
        raise ValueError("Require parameters <= moments < observations")
    lag = _bandwidth(lags, 1, n)
    arrays = []
    for frame in loadings.values():
        if not isinstance(frame, pd.DataFrame) or not frame.columns.equals(a.columns):
            raise ValueError("Expected matching moment columns")
        values = _prefix(frame, as_of)
        if not values.index.equals(a.index):
            raise ValueError("Expected aligned moment observations")
        arrays.append(values.to_numpy())
    b = np.stack(arrays, axis=2)
    design = b.mean(axis=0)
    mean = a.to_numpy().mean(axis=0)
    first, _, rank, singular = np.linalg.lstsq(design, mean, rcond=None)
    if rank != len(loadings):
        raise ValueError("Underidentified moment Jacobian")

    # Whiten with the first-step HAC estimate. Solve the weighted problem by QR
    # to avoid squaring the condition number in the normal equations.
    root = _positive_definite(_bartlett(a.to_numpy() - b @ first, lag))
    transform = np.linalg.solve(root, np.eye(count))
    weighted = transform @ design
    if np.linalg.matrix_rank(weighted) < len(loadings):
        raise ValueError("Rank-deficient weighted moment Jacobian")
    q, upper = np.linalg.qr(weighted)
    influence = np.linalg.solve(upper, q.T @ transform)
    theta = influence @ mean
    moments = a.to_numpy() - b @ theta
    covariance = influence @ _bartlett(moments, lag) @ influence.T / n
    _positive_definite(covariance)
    weight = transform.T @ transform
    test = None
    df = count - len(loadings)
    if df:
        errors = transform @ moments.mean(axis=0)
        statistic = float(n * (errors @ errors))
        test = dict(statistic=statistic, df=df, p_value=float(chi2.sf(statistic, df)))
    names = list(loadings)
    diagnostics = dict(nobs=n, moments=count, parameters=len(names), lags=lag,
                       condition_number=float(singular[0] / singular[-1]),
                       weight_condition_number=float(np.linalg.cond(weight)))
    return LinearGMM(pd.Series(first, names), pd.Series(theta, names),
                     pd.DataFrame((covariance + covariance.T) / 2, names, names),
                     pd.DataFrame(weight, a.columns, a.columns),
                     pd.DataFrame(moments, a.index, a.columns), test, diagnostics)
