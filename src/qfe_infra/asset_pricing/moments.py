"""Spanning of traded factors and normalized linear pricing kernels."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..econometrics.evaluation import _bartlett
from ..econometrics.gmm import LinearGMM, linear_gmm
from ..econometrics.regression import Regression, _bandwidth, _wald, ols
from .sample import _sample


@dataclass
class Spanning:
    regressions: dict[str, Regression]
    alphas: pd.DataFrame
    covariance: pd.DataFrame
    joint_test: dict


def factor_spanning(candidates, benchmarks, *, as_of=None, lags=0):
    """Joint zero-alpha test for traded excess returns with unrestricted financing."""
    y, x = _sample(candidates, benchmarks, as_of)
    if not y.columns.intersection(x.columns).empty:
        raise ValueError("Use disjoint benchmark and candidate names")
    n = len(y)
    lag = _bandwidth(lags, 1, n)
    fits = {c: ols(y[c], x, cov="hac", lags=lag) for c in y}
    table = pd.DataFrame({c: fit.table().loc["const"] for c, fit in fits.items()}).T
    # Each intercept is a weighted sum of its returns with common design weights.
    # Stack the influence series before applying HAC to retain cross-equation dependence.
    design = np.column_stack([np.ones(n), x])
    weights = np.linalg.pinv(design)[0] * n
    errors = np.column_stack([fit.residuals for fit in fits.values()])
    cov = _bartlett(weights[:, None] * errors, lag) / (n - design.shape[1])
    test = _wald(table.coefficient.to_numpy(), cov)
    return Spanning(fits, table, pd.DataFrame(cov, y.columns, y.columns), test)


@dataclass
class LinearSDF:
    fit: LinearGMM
    factor_means: pd.Series
    risk_prices: pd.Series
    sdf: pd.Series
    pricing_errors: pd.Series

    def evaluate(self, excess_returns, factor_returns, *, as_of=None):
        """Return dated Euler products on later observations, freezing training means and slopes."""
        r, f = _sample(excess_returns, factor_returns, as_of)
        if f.index[0] <= self.sdf.index[-1] or not f.columns.equals(self.factor_means.index):
            raise ValueError("Expected subsequent sessions and the same ordered factors")
        discount = 1 - (f - self.factor_means) @ self.fit.params
        return r.mul(discount, axis=0)


def linear_sdf(excess_returns, factor_returns, *, as_of=None, lags=0):
    """Estimate m = 1 - (f - E[f])'b using two-step GMM on excess-return moments."""
    r, f = _sample(excess_returns, factor_returns, as_of)
    if np.linalg.matrix_rank(np.column_stack([np.ones(len(f)), f])) <= f.shape[1]:
        raise ValueError("Underidentified SDF: constant or collinear factors")
    means = f.mean()
    innovations = f - means
    # Plug-in E[f] changes the influence series by E[r] * (f - E[f])'b.
    # Center r in the loading only. This preserves sample mean Euler errors.
    centered = r - r.mean()
    loadings = {k: centered.mul(innovations[k], axis=0) for k in f}
    fit = linear_gmm(r, loadings, lags=lags)
    sdf = (1 - innovations @ fit.params).rename("sdf")
    prices = (innovations.T @ innovations / len(f)) @ fit.params
    return LinearSDF(fit, means, prices.rename("risk_price"), sdf,
                     r.mul(sdf, axis=0).mean().rename("pricing_error"))
