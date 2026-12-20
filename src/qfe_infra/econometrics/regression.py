"""Named regression inputs and inference. Never align or drop rows implicitly."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import durbin_watson, jarque_bera


def _check_index(index):
    if not len(index) or not index.is_unique or index.to_frame(index=False).isna().any().any():
        raise ValueError("Expected nonempty, unique, nonmissing observation keys")


def _ordered(index):
    if isinstance(index, pd.MultiIndex) or not index.is_monotonic_increasing:
        raise ValueError("Expected one ordered time series, not stacked panel rows")


def _numeric(data):
    _check_index(data.index)
    if any(dtype.kind not in "iuf" for dtype in data.dtypes):
        raise ValueError("Expected real numeric columns")
    if not np.isfinite(data.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Expected finite data. Resolve missing observations explicitly")
    return data.astype(float)


def _series(y):
    if not isinstance(y, pd.Series):
        raise ValueError("Expected a Series")
    return _numeric(y.to_frame("y"))["y"].rename(y.name)


def _frame(x, index):
    if (not isinstance(x, pd.DataFrame) or not x.index.equals(index)
            or not x.columns.is_unique or any(not isinstance(c, str) or not c for c in x)):
        raise ValueError("Expected aligned DataFrame with distinct nonempty column names")
    return _numeric(x)


def _design(x, index, intercept):
    x = _frame(x, index)
    if intercept:
        x.insert(0, "const", 1.)
    matrix = x.to_numpy()
    if not x.shape[1] or len(x) <= x.shape[1]:
        raise ValueError("Expected regressors and positive residual degrees of freedom")
    if np.linalg.matrix_rank(matrix) < x.shape[1]:
        raise ValueError("Rank-deficient regression design")
    return x


def _bandwidth(lags, horizon, n):
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Expected positive integer horizon")
    if lags is None:
        lags = horizon - 1
    if type(lags) is not int or not horizon - 1 <= lags < n:
        raise ValueError("Need horizon - 1 <= lags < number of dates")
    return lags


def _wald(delta, covariance):
    if (np.linalg.matrix_rank(covariance) != len(delta)
            or np.linalg.eigvalsh(covariance).min() <= 0):
        raise ValueError("Restriction covariance is singular or indefinite")
    statistic = float(delta @ np.linalg.solve(covariance, delta))
    return dict(statistic=statistic, df=len(delta), p_value=float(stats.chi2.sf(statistic, len(delta))))


@dataclass
class Regression:
    params: pd.Series
    covariance: pd.DataFrame
    residuals: pd.Series
    fitted: pd.Series
    df_resid: int
    inference_df: int
    diagnostics: dict

    def table(self, confidence=.95):
        """Student reference intervals. Invalid sandwich variances remain undefined."""
        if not 0 < confidence < 1:
            raise ValueError("Confidence must be between zero and one")
        variance = pd.Series(np.diag(self.covariance), index=self.params.index)
        se = np.sqrt(variance.where(variance > 0))
        t = self.params / se
        margin = stats.t.ppf((1 + confidence) / 2, self.inference_df) * se
        return pd.DataFrame(dict(coefficient=self.params, std_error=se, t=t,
                                 p_value=2 * stats.t.sf(t.abs(), self.inference_df),
                                 lower=self.params - margin, upper=self.params + margin))

    def wald(self, restrictions, values=None):
        """Test R beta = r using a named restriction matrix and asymptotic chi-square."""
        if not isinstance(restrictions, pd.DataFrame) or not restrictions.columns.equals(self.params.index):
            raise ValueError("Expected restriction columns in coefficient order")
        r = _numeric(restrictions).to_numpy()
        delta = r @ self.params.to_numpy()
        if values is not None:
            if not isinstance(values, pd.Series) or not values.index.equals(restrictions.index):
                raise ValueError("Expected restriction values aligned with rows")
            delta -= _series(values).to_numpy()
        v = r @ self.covariance.to_numpy() @ r.T
        return _wald(delta, v)


def _result(params, covariance, residuals, y, df, diagnostics, inference_df=None):
    covariance = np.asarray(covariance, dtype=float)
    if not (np.isfinite(params).all() and np.isfinite(covariance).all() and np.isfinite(residuals).all()):
        raise ValueError("Nonfinite regression result")
    if df < 1:
        raise ValueError("No residual degrees of freedom")
    covariance = (covariance + covariance.T) / 2
    diagnostics.update(nobs=len(y), df_resid=int(df), inference_df=int(inference_df or df),
                       indefinite=bool(np.linalg.eigvalsh(covariance).min() < 0),
                       nonpositive_variance=bool((np.diag(covariance) <= 0).any()))
    residuals = pd.Series(np.asarray(residuals).ravel(), index=y.index, name="residual")
    cov = pd.DataFrame(covariance, index=params.index, columns=params.index)
    return Regression(params, cov, residuals, (y - residuals).rename("fitted"),
                      int(df), int(inference_df or df), diagnostics)


def _clusters(groups, index):
    if isinstance(groups, pd.Series):
        groups = groups.to_frame()
    if (not isinstance(groups, pd.DataFrame) or groups.shape[1] not in (1, 2)
            or not groups.index.equals(index) or groups.isna().any().any()):
        raise ValueError("Expected one or two aligned nonmissing cluster columns")
    codes = np.column_stack([pd.factorize(groups.iloc[:, j])[0] for j in range(groups.shape[1])])
    counts = (codes.max(axis=0) + 1).tolist()
    if min(counts) < 2:
        raise ValueError("Each dimension needs at least two clusters")
    return codes, counts


def ols(y, x, *, intercept=True, cov="classical", lags=None, horizon=1, clusters=None):
    """OLS with classical, HC0–HC3, Bartlett HAC or one/two-way CR1 inference."""
    y = _series(y)
    design = _design(x, y.index, intercept)
    if (clusters is not None) != (cov == "cluster"):
        raise ValueError("Supply groups only with cov='cluster'")
    if cov != "hac" and (lags is not None or horizon != 1):
        raise ValueError("Overlapping series require explicit HAC inference")
    matrix = design.to_numpy()
    fit = OLS(y.to_numpy(), matrix, missing="raise").fit()
    if fit.model.rank != design.shape[1]:
        raise ValueError("Numerically rank-deficient regression design")
    residual = fit.resid
    if np.linalg.norm(residual) <= 1e-13 * np.linalg.norm(y):
        raise ValueError("Exact fit or zero response: residual inference undefined")
    leverage = (matrix * fit.model.pinv_wexog.T).sum(axis=1)
    diagnostics = dict(estimator="ols", covariance=cov, rank=int(fit.model.rank),
                       condition_number=float(fit.condition_number), max_leverage=float(leverage.max()),
                       r_squared=float(fit.rsquared) if y.nunique() > 1 else None,
                       adj_r_squared=float(fit.rsquared_adj) if y.nunique() > 1 else None,
                       jarque_bera_p=float(jarque_bera(residual)[1]))
    if not isinstance(y.index, pd.MultiIndex) and y.index.is_monotonic_increasing:
        diagnostics["durbin_watson"] = float(durbin_watson(residual))
    if intercept and x.shape[1] and np.ptp(residual ** 2) > 0:
        diagnostics["breusch_pagan_p"] = float(het_breuschpagan(residual, matrix, robust=True)[1])
    df = int(fit.df_resid)
    inference_df = df
    if cov == "classical":
        robust = fit
    elif cov in ("HC0", "HC1", "HC2", "HC3"):
        if cov in ("HC2", "HC3") and leverage.max() >= 1 - 1e-12:
            raise ValueError("Unit leverage prevents HC2/HC3 inference")
        robust = fit.get_robustcov_results(cov_type=cov)
    elif cov == "hac":
        _ordered(y.index)
        bandwidth = _bandwidth(lags, horizon, len(y))
        diagnostics.update(lags=bandwidth, horizon=horizon)
        robust = fit.get_robustcov_results(cov_type="HAC", maxlags=bandwidth, use_correction=True)
    elif cov == "cluster":
        codes, counts = _clusters(clusters, y.index)
        diagnostics.update(cluster_counts=counts)
        inference_df = min(counts) - 1
        robust = fit.get_robustcov_results(cov_type="cluster", groups=codes, use_correction=True)
    else:
        raise ValueError("Unknown covariance estimator")
    return _result(pd.Series(fit.params, index=design.columns), robust.cov_params(),
                   residual, y, df, diagnostics, inference_df)
