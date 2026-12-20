"""Close-time return windows and annualized covariance on a common sample."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..universe.membership import session_label


@dataclass
class RiskEstimate:
    returns: pd.DataFrame
    covariance: pd.DataFrame
    coverage: pd.DataFrame
    effective_samples: float


def estimate_risk(panel, *, as_of, window=60, minimum=40, half_life=None,
                  shrinkage=.1, periods=252, symbols=None):
    """Use current eligible names, with no synthetic prices or pairwise deletion."""
    if type(window) is not int or type(minimum) is not int or not 2 <= minimum <= window:
        raise ValueError("Require 2 <= minimum <= window in sessions")
    if (not 0 <= shrinkage <= 1 or not np.isfinite(periods) or periods <= 0
            or half_life is not None and (not np.isfinite(half_life) or half_life <= 0)):
        raise ValueError("Invalid shrinkage, annualization or half-life")
    day = session_label(as_of)
    if day not in panel.sessions:
        raise ValueError("Expected a panel session")
    names = panel.symbols if symbols is None else tuple(symbols)
    if (isinstance(symbols, str) or len(set(names)) != len(names)
            or not set(names).issubset(panel.symbols)):
        raise ValueError("Expected distinct panel symbols")
    r = panel.history("returns", as_of=day).tail(window).loc[:, list(names)]
    eligible = panel.history("eligible", as_of=day).loc[day, list(names)]
    if np.isinf(r.to_numpy()).any():
        raise ValueError("Nonfinite returns")
    coverage = pd.DataFrame({"eligible": eligible, "observations": r.count()})
    coverage["included"] = eligible & coverage.observations.ge(minimum)
    common = r.loc[:, coverage.included].dropna()
    if common.empty or len(common) < minimum:
        raise ValueError("Insufficient common return observations")
    ages = (len(r) - 1) - r.index.get_indexer(common.index)
    weights = np.ones(len(common)) if half_life is None else np.exp2(-ages / half_life)
    weights /= weights.sum()
    correction = 1 - weights @ weights
    if not correction > 1e-12:
        raise ValueError("Insufficient effective observations")
    values = common.to_numpy()
    centered = values - weights @ values
    sample = (centered.T * weights) @ centered * (periods / correction)
    matrix = (1 - shrinkage) * sample + shrinkage * np.diag(sample.diagonal())
    cov = pd.DataFrame(matrix, index=common.columns, columns=common.columns)
    return RiskEstimate(common, cov, coverage, float(1 / (weights @ weights)))


def covariance_array(cov):
    if (not isinstance(cov, pd.DataFrame) or cov.empty or not cov.index.is_unique
            or cov.index.hasnans or not cov.index.equals(cov.columns)):
        raise ValueError("Expected a square covariance with identical unique axes")
    matrix = cov.to_numpy(dtype=float)
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-14):
        raise ValueError("Expected finite symmetric covariance")
    matrix = (matrix + matrix.T) / 2
    if np.linalg.eigvalsh(matrix)[0] < -1e-12:
        raise ValueError("Covariance must be positive semidefinite")
    return matrix
