"""Panel estimators on the project's (UTC session, symbol) key."""
import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects
from linearmodels.panel.utility import AbsorbingEffectError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..universe.membership import session_label
from .regression import _bandwidth, _design, _result, _series


def _axes(index):
    if not isinstance(index, pd.MultiIndex) or list(index.names) != ["datetime", "symbol"]:
        raise ValueError("Expected (datetime, symbol) keys")
    dates, symbols = index.get_level_values(0), index.get_level_values(1)
    if (not isinstance(dates, pd.DatetimeIndex) or str(dates.tz) != "UTC"
            or not dates.equals(dates.normalize()) or not dates.is_monotonic_increasing
            or any(not isinstance(s, str) or not s for s in symbols.unique())):
        raise ValueError("Expected ordered UTC sessions and named symbols")
    if min(dates.nunique(), symbols.nunique()) < 2:
        raise ValueError("Need multiple dates and symbols")
    return dates, symbols


def _connected(dates, symbols):
    # The usual T + N - 1 fixed-effect count assumes a connected observation graph.
    t, n = dates.nunique(), symbols.nunique()
    i, j = pd.factorize(dates)[0], pd.factorize(symbols)[0] + t
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(t + n, t + n))
    return connected_components(graph, directed=False, return_labels=False) == 1


def panel_regression(y, x, *, effects="both", cov="two_way", lags=None, horizon=1):
    """Estimate pooled, fixed-effect or random-intercept models on a long panel."""
    y = _series(y)
    dates, symbols = _axes(y.index)
    nt, ns = dates.nunique(), symbols.nunique()
    if effects not in ("pooled", "entity", "time", "both", "random"):
        raise ValueError("Unknown panel effects")
    design = _design(x, y.index, effects in ("pooled", "random"))
    if not x.shape[1] or (x.nunique() <= 1).any():
        raise ValueError("Supply nonconstant regressors without an intercept")
    if effects == "both" and not _connected(dates, symbols):
        raise ValueError("Disconnected panel: two-way effect levels are not identified")
    absorbed = {"entity": ns, "time": nt, "both": ns + nt - 1}.get(effects, 0)
    if len(y) <= design.shape[1] + absorbed:
        raise ValueError("No residual degrees of freedom after absorption")
    if effects == "random" and (ns <= design.shape[1] or len(y) <= ns + design.shape[1]):
        raise ValueError("Insufficient between or within variation for random effects")
    diagnostics = dict(estimator=effects, covariance=cov, entities=ns, sessions=nt,
                       balanced=len(y) == ns * nt, horizon=horizon)
    options = {}
    inference_df = None
    bandwidth = _bandwidth(lags, horizon, nt)
    if cov != "kernel" and lags is not None:
        raise ValueError("Bandwidth is only applicable to kernel inference")
    if horizon > 1 and cov not in ("kernel", "entity", "two_way"):
        raise ValueError("Overlapping labels need time dependence within symbols")
    if cov == "kernel":
        options.update(cov_type="kernel", kernel="bartlett", bandwidth=bandwidth)
        diagnostics["lags"] = bandwidth
    elif cov in ("entity", "time", "two_way"):
        entity, time = cov != "time", cov != "entity"
        options.update(cov_type="clustered", cluster_entity=entity, cluster_time=time, group_debias=True)
        counts = [k for k, use in [(ns, entity), (nt, time)] if use]
        diagnostics["cluster_counts"] = counts
        inference_df = min(counts) - 1
    elif cov in ("classical", "HC1"):
        options.update(cov_type="unadjusted" if cov == "classical" else "robust")
    else:
        raise ValueError("Unknown panel covariance")

    # linearmodels expects entity first. Keep the original order for the caller.
    dep, exog = y.rename("response").swaplevel(), design.swaplevel()
    try:
        if effects == "pooled":
            fit = PooledOLS(dep, exog).fit(**options)
        elif effects == "random":
            fit = RandomEffects(dep, exog).fit(**options)
        else:
            model = PanelOLS(dep, exog, entity_effects=effects != "time", time_effects=effects != "entity")
            fit = model.fit(auto_df=False, count_effects=True, **options)
    except AbsorbingEffectError as exc:
        raise ValueError("Regressor absorbed by fixed effects") from exc
    if fit.nobs != len(y) or not fit.resids.index.equals(dep.index):
        raise ValueError("Panel estimation changed sample keys")
    residuals = fit.resids if effects != "random" else dep - exog @ fit.params
    if np.linalg.norm(residuals) <= 1e-13 * np.linalg.norm(y):
        raise ValueError("Exact panel fit: residual inference undefined")
    diagnostics["r_squared"] = float(fit.rsquared)
    return _result(fit.params, fit.cov, residuals, y, fit.df_resid, diagnostics, inference_df)


def factor_regression(dataset, *, horizon, as_of, effects="both", cov="kernel", lags=None):
    """Use mature training rows only. Never pool validation or test labels into inference."""
    cutoff = session_label(as_of)
    if type(horizon) is not int or horizon not in dataset.y:
        raise ValueError("Horizon absent from dataset")
    if not dataset.X.index.equals(dataset.y.index):
        raise ValueError("Misaligned dataset labels")
    x, y = dataset.samples("train", as_of=cutoff)
    days = x.index.get_level_values("datetime").unique()
    if cov == "kernel":
        expected = dataset.split.loc[days[0]:days[-1]].index
        if not days.equals(expected):
            raise ValueError("Missing entire sessions would compress the HAC timeline")
    last_maturity = dataset.maturity.loc[days, horizon]
    if last_maturity.isna().any() or last_maturity.max() > cutoff:
        raise ValueError("Unmatured labels")
    fit = panel_regression(y[horizon], x, effects=effects, cov=cov, lags=lags, horizon=horizon)
    fit.diagnostics.update(partition="train", as_of=cutoff.isoformat(),
                           first_signal=days.min().isoformat(), last_signal=days.max().isoformat(),
                           last_maturity=last_maturity.max().isoformat())
    return fit
