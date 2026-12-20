"""Estimators conditional on the researcher's identifying assumptions."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from linearmodels.iv import IV2SLS

from ..universe.membership import session_label
from .panel import _axes, panel_regression
from .regression import Regression, _clusters, _design, _frame, _result, _series, ols
from .timeseries import _prefix


@dataclass
class InstrumentalVariables:
    regression: Regression
    first_stage: pd.DataFrame


def _controls(controls, index):
    return pd.DataFrame(index=index) if controls is None else _frame(controls, index)


def iv_2sls(y, endogenous, instruments, *, controls=None, cov="HC1", clusters=None):
    """2SLS. Supply excluded instruments only. Always include exogenous controls in Z."""
    y = _series(y)
    endog, excluded = _frame(endogenous, y.index), _frame(instruments, y.index)
    if not endog.shape[1] or excluded.shape[1] < endog.shape[1]:
        raise ValueError("Insufficient excluded instruments")
    exog = _design(_controls(controls, y.index), y.index, True)
    if not exog.columns.append(endog.columns).append(excluded.columns).is_unique:
        raise ValueError("Regressor and instrument names must be disjoint")
    x = _design(pd.concat([exog, endog], axis=1), y.index, False)
    z = _design(pd.concat([exog, excluded], axis=1), y.index, False)
    projected = z.to_numpy() @ np.linalg.lstsq(z.to_numpy(), x.to_numpy(), rcond=None)[0]
    if np.linalg.matrix_rank(projected) != x.shape[1]:
        raise ValueError("Underidentified second stage")
    diagnostics = dict(estimator="2sls", covariance=cov, instruments=list(excluded),
                       endogenous=list(endog), overidentifying=excluded.shape[1] - endog.shape[1])
    options = {}
    inference_df = None
    if (clusters is not None) != (cov == "cluster"):
        raise ValueError("Supply cluster IDs only with cluster inference")
    if cov == "cluster":
        codes, counts = _clusters(clusters, y.index)
        options.update(cov_type="clustered", clusters=codes)
        diagnostics["cluster_counts"] = counts
        inference_df = min(counts) - 1
    elif cov in ("classical", "HC1"):
        options.update(cov_type="unadjusted" if cov == "classical" else "robust")
    else:
        raise ValueError("Unsupported IV covariance")
    fit = IV2SLS(y, exog, endog, excluded).fit(debiased=True, **options)
    first = fit.first_stage.diagnostics.rename(columns={
        "partial.rsquared": "partial_r_squared", "shea.rsquared": "shea_r_squared",
        "f.stat": "statistic", "f.pval": "p_value", "f.dist": "distribution",
    })
    diagnostics["r_squared"] = float(fit.rsquared)
    return InstrumentalVariables(
        _result(fit.params, fit.cov, fit.resids, y, fit.df_resid, diagnostics, inference_df), first)


def difference_in_differences(y, treated, intervention, *, controls=None, dynamic=False, as_of=None):
    """Common adoption, permanent treatment, never-treated controls and a balanced window."""
    if not isinstance(y, pd.Series) or not isinstance(y.index, pd.MultiIndex):
        raise ValueError("Expected panel outcomes")
    dates, _ = _axes(y.index)
    if as_of is not None:
        keep = dates <= session_label(as_of)
        if controls is not None:
            if not controls.index.equals(y.index):
                raise ValueError("Misaligned controls")
            controls = controls.loc[keep]
        y = y.loc[keep]
    y = _series(y)
    dates, symbols = _axes(y.index)
    days = dates.unique()
    if len(y) != len(days) * symbols.nunique():
        raise ValueError("Select a balanced event window explicitly")
    if isinstance(treated, str):
        raise ValueError("Pass a collection of treated symbols")
    treated = set(treated)
    if not treated.issubset(set(symbols)) or min(len(treated), symbols.nunique() - len(treated)) < 2:
        raise ValueError("Need at least two treated and two never-treated units")
    event = session_label(intervention)
    if event not in days or event == days[0]:
        raise ValueError("Require an observed intervention and a pre-period")
    relative = days.get_indexer(dates) - days.get_loc(event)
    exposure = symbols.isin(treated)
    if dynamic:
        columns = {f"event_{h}": (exposure & (relative == h)).astype(float)
                   for h in np.unique(relative) if h != -1}
    else:
        columns = {"treatment": (exposure & (relative >= 0)).astype(float)}
    x = pd.concat([pd.DataFrame(columns, index=y.index), _controls(controls, y.index)], axis=1)
    fit = panel_regression(y, x, effects="both", cov="entity")
    fit.diagnostics.update(design="event_study" if dynamic else "did", intervention=event.isoformat(),
                           treated=sorted(treated), reference=-1 if dynamic else None)
    return fit


def local_projections(y, shock, *, max_horizon, controls=None, lags=1, bandwidth=None,
                      as_of=None, confidence=.95):
    """Regress y[t+h] on a supplied shock at t, its lags, lagged y and dated controls."""
    if not isinstance(y, pd.Series) or not isinstance(shock, pd.Series) or not y.index.equals(shock.index):
        raise ValueError("Expected aligned outcome and shock series")
    if controls is not None and not controls.index.equals(y.index):
        raise ValueError("Misaligned controls")
    if (type(lags) is not int or lags < 0 or type(max_horizon) is not int or max_horizon < 0
            or (bandwidth is not None and (type(bandwidth) is not int or bandwidth < max_horizon))):
        raise ValueError("Invalid lag, horizon or HAC bandwidth")
    y, shock = _prefix(y, as_of), _prefix(shock, as_of)
    if controls is not None:
        controls = controls.loc[y.index]
    columns = {"shock": shock}
    for lag in range(1, lags + 1):
        columns[f"L{lag}.outcome"] = y.shift(lag)
        columns[f"L{lag}.shock"] = shock.shift(lag)
    x = pd.concat([pd.DataFrame(columns), _controls(controls, y.index)], axis=1)
    estimates = []
    for h in range(max_horizon + 1):
        design = x.iloc[lags:len(y) - h]
        if design.empty:
            raise ValueError("Insufficient projection window")
        outcome = y.shift(-h).loc[design.index]
        # h+1 forecast errors may share h shocks.
        fit = ols(outcome, design, cov="hac", horizon=h + 1, lags=bandwidth)
        estimates.append(dict(horizon=h, nobs=len(outcome), last_origin=design.index[-1],
                              last_outcome=y.index[-1], hac_lags=fit.diagnostics["lags"],
                              **fit.table(confidence).loc["shock"].to_dict()))
    return pd.DataFrame(estimates).set_index("horizon")
