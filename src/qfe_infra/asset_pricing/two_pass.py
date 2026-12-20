"""Trailing time-series exposures and dated cross-sectional prices of risk."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..econometrics.regression import _bandwidth, ols
from .sample import _sample


def _solve(x, y, day):
    # Both passes need point estimates even in an exactly priced synthetic market.
    params, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    if rank < x.shape[1]:
        raise ValueError(f"Rank-deficient pricing design on {day}")
    if not np.isfinite(params).all():
        raise ValueError(f"Nonfinite pricing estimate on {day}")
    return params, singular[0] / singular[-1]


@dataclass
class Exposures:
    betas: pd.DataFrame
    alphas: pd.Series
    windows: pd.DataFrame


def rolling_exposures(excess_returns, factor_returns, *, window, as_of=None):
    """Jointly solve all asset equations through each formation close, including the last."""
    r, f = _sample(excess_returns, factor_returns, as_of)
    if type(window) is not int or not f.shape[1] + 1 < window <= len(r):
        raise ValueError("Need factors + 1 < window <= available sessions")
    x = np.column_stack([np.ones(len(f)), f])
    y = r.to_numpy()
    days = r.index[window - 1:].rename("datetime")
    params, conditions = [], []
    for start, day in enumerate(days):
        rows = slice(start, start + window)
        coef, cond = _solve(x[rows], y[rows], day)
        params.append(coef.T)
        conditions.append(cond)
    index = pd.MultiIndex.from_product([days, r.columns], names=["datetime", "symbol"])
    estimates = np.vstack(params)
    windows = pd.DataFrame(dict(start=r.index[:len(days)], nobs=window,
                                condition_number=conditions), index=days)
    return Exposures(pd.DataFrame(estimates[:, 1:], index=index, columns=f.columns),
                     pd.Series(estimates[:, 0], index=index, name="alpha"), windows)


def _mean_table(prices, lags):
    design = pd.DataFrame(index=prices.index)
    rows = {}
    for name, values in prices.items():
        if np.linalg.norm(values - values.mean()) <= 1e-13 * np.linalg.norm(values):
            # Deterministic series have no sampling variance to studentize.
            rows[name] = dict(coefficient=values.mean(), std_error=np.nan, t=np.nan,
                              p_value=np.nan, lower=np.nan, upper=np.nan)
        else:
            rows[name] = ols(values, design, cov="hac", lags=lags).table().loc["const"].to_dict()
    return pd.DataFrame.from_dict(rows, orient="index")


@dataclass
class FamaMacBeth:
    exposures: Exposures
    coefficients: pd.DataFrame
    inference: pd.DataFrame
    residuals: pd.DataFrame
    diagnostics: pd.DataFrame
    lags: int

    @property
    def risk_prices(self):
        return self.coefficients.drop(columns="const", errors="ignore")


def fama_macbeth(excess_returns, factor_returns, *, window, as_of=None, intercept=True, lags=0):
    """Regress realized returns at t on betas through t-1. Weight dates equally."""
    r, f = _sample(excess_returns, factor_returns, as_of)
    if type(intercept) is not bool or r.shape[1] <= f.shape[1] + int(intercept):
        raise ValueError("Need a boolean intercept and positive cross-sectional residual degrees of freedom")
    if type(window) is not int or len(r) - window < 2:
        raise ValueError("Need at least two pricing dates after the exposure window")
    lags = _bandwidth(lags, 1, len(r) - window)
    exposures = rolling_exposures(r, f, window=window, as_of=r.index[-2])
    betas = exposures.betas.to_numpy().reshape(-1, r.shape[1], f.shape[1])
    days = r.index[window:].rename("datetime")
    prices, errors, conditions = [], [], []
    for day, y, b in zip(days, r.iloc[window:].to_numpy(), betas, strict=True):
        design = np.column_stack([np.ones(len(y)), b]) if intercept else b
        coef, cond = _solve(design, y, day)
        prices.append(coef)
        errors.append(y - design @ coef)
        conditions.append(cond)
    columns = f.columns.insert(0, "const") if intercept else f.columns
    prices = pd.DataFrame(prices, index=days, columns=columns)
    diagnostics = pd.DataFrame(dict(formation=exposures.windows.index, assets=r.shape[1],
                                    condition_number=conditions), index=days)
    return FamaMacBeth(exposures, prices, _mean_table(prices, lags),
                       pd.DataFrame(errors, index=days, columns=r.columns), diagnostics, lags)
