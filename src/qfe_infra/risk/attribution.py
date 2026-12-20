"""Euler volatility attribution, active risk and weighted asset exposures."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estimate import covariance_array


@dataclass
class Attribution:
    volatility: float
    cash: float
    assets: pd.DataFrame
    exposures: pd.Series
    tracking_error: float | None
    beta: float | None


def aligned(series, index, name, *, weights=False):
    if not isinstance(series, pd.Series) or not series.index.equals(index):
        raise ValueError(f"Expected aligned {name}")
    values = series.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (weights and (values.min() < 0 or values.sum() > 1 + 1e-10)):
        raise ValueError(f"Invalid {name}")
    return values


def attribute(covariance, weights, *, exposures=None, benchmark=None):
    matrix = covariance_array(covariance)
    index = covariance.index
    w = aligned(weights, index, "weights", weights=True)
    variance = max(0., w @ matrix @ w)
    vol = float(np.sqrt(variance))
    marginal = matrix @ w / vol if vol else np.full_like(w, np.nan)
    component = w * marginal if vol else np.zeros_like(w)
    table = pd.DataFrame(dict(weight=w, marginal=marginal, contribution=component,
                              risk_share=component / vol if vol else np.nan), index=index)
    exposure = pd.Series(dtype=float)
    if exposures is not None:
        if (not exposures.index.equals(index) or not exposures.columns.is_unique
                or not np.isfinite(exposures.to_numpy(dtype=float)).all()):
            raise ValueError("Expected aligned finite exposures")
        exposure = pd.Series(w @ exposures.to_numpy(dtype=float), index=exposures.columns)
    tracking = beta = None
    if benchmark is not None:
        b = aligned(benchmark, index, "benchmark", weights=True)
        active = w - b
        table["active_weight"] = active
        tracking = float(np.sqrt(max(0., active @ matrix @ active)))
        reference = b @ matrix @ b
        if reference > 0:
            beta = float(w @ matrix @ b / reference)
    return Attribution(vol, max(0., 1 - float(w.sum())), table, exposure, tracking, beta)
