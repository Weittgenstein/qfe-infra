"""One observation per period. Fit only the prefix visible at the supplied cutoff."""
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tools.sm_exceptions import InterpolationWarning, CollinearityWarning
from statsmodels.tsa.stattools import adfuller, coint, kpss

from .regression import _check_index, _frame, _ordered, _series, ols


def _prefix(data, as_of):
    if not isinstance(data, (pd.Series, pd.DataFrame)):
        raise ValueError("Expected a time-indexed Series or DataFrame")
    _check_index(data.index)
    _ordered(data.index)
    if as_of is not None:
        if isinstance(data.index, pd.DatetimeIndex):
            as_of = pd.Timestamp(as_of)
            if as_of.tz is None and str(data.index.tz) == "UTC":
                as_of = as_of.tz_localize("UTC")
        if as_of not in data.index:
            raise ValueError("Cutoff must be an observed period")
        data = data.loc[:as_of]
    if isinstance(data, pd.Series):
        return _series(data)
    if not data.shape[1]:
        raise ValueError("Expected at least one time series")
    return _frame(data, data.index)


def _lags(n, lags):
    if type(lags) is not int or lags < 1 or n < 2 * lags + 5:
        raise ValueError("Too few observations for requested positive lag order")


def time_diagnostics(y, *, lags=5, as_of=None):
    """Constant-only ADF and KPSS, residual autocorrelation and ARCH LM tests."""
    y = _prefix(y, as_of)
    if not isinstance(y, pd.Series) or y.nunique() < 2:
        raise ValueError("Need one nonconstant series")
    _lags(len(y), lags)
    values = y.to_numpy()
    adf = adfuller(values, maxlag=lags, regression="c", autolag=None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", InterpolationWarning)
        kp = kpss(values, regression="c", nlags=lags)
    if not np.isfinite([adf[0], adf[1], kp[0], kp[1]]).all():
        raise ValueError("Degenerate ADF or KPSS regression")
    bound = any(issubclass(w.category, InterpolationWarning) for w in caught)
    lb = acorr_ljungbox(values, lags=[lags], return_df=True).iloc[0]
    arch = het_arch(values - values.mean(), nlags=lags)
    return pd.DataFrame([
        ("ADF", adf[0], adf[1], False, "unit root"),
        ("KPSS", kp[0], kp[1], bound, "level stationary"),
        ("Ljung-Box", lb.lb_stat, lb.lb_pvalue, False, "zero autocorrelations"),
        ("ARCH-LM", arch[0], arch[1], False, "no ARCH"),
    ], columns=["test", "statistic", "p_value", "p_at_bound", "null"]).set_index("test")


@dataclass
class Cointegration:
    intercept: float
    hedge_ratio: float
    spread: pd.Series
    statistic: float
    p_value: float
    critical_values: dict


def cointegration(y, x, *, lags=1, as_of=None):
    """Engle–Granger with constant, fixed ADF lag order and MacKinnon p-value."""
    if not isinstance(x, pd.Series) or not isinstance(y, pd.Series) or not y.index.equals(x.index):
        raise ValueError("Expected two aligned series")
    y, x = _prefix(y, as_of), _prefix(x, as_of)
    _lags(len(y), lags)
    fit = ols(y, x.to_frame("hedge"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CollinearityWarning)
        try:
            stat, p, critical = coint(y, x, trend="c", maxlag=lags, autolag=None)
        except CollinearityWarning as error:
            raise ValueError("Nearly collinear pair") from error
    return Cointegration(float(fit.params["const"]), float(fit.params["hedge"]),
                         fit.residuals.rename("spread"), float(stat), float(p),
                         dict(zip(("1%", "5%", "10%"), critical.tolist())))


@dataclass
class Autoregression:
    coefficients: pd.DataFrame
    residuals: pd.DataFrame
    innovation_covariance: pd.DataFrame
    forecasts: pd.DataFrame
    spectral_radius: float
    cutoff: object

    @property
    def stable(self):
        return self.spectral_radius < 1


def autoregression(data, *, lags=1, steps=1, as_of=None):
    """AR(p) or reduced-form VAR(p). Forecast steps count future observations."""
    history = _prefix(data, as_of)
    if isinstance(history, pd.Series):
        history = history.to_frame(history.name if isinstance(history.name, str) else "y")
    if type(steps) is not int or steps < 1:
        raise ValueError("Expected positive integer steps")
    n, k = history.shape
    _lags(n, lags)
    if n - lags - 1 - k * lags < k:
        raise ValueError("Insufficient history for full innovation covariance")
    lagged = pd.concat([history.shift(h).add_prefix(f"L{h}.") for h in range(1, lags + 1)], axis=1)
    lagged = lagged.iloc[lags:]
    fits = {c: ols(history[c].iloc[lags:], lagged) for c in history}
    beta = pd.DataFrame({c: f.params for c, f in fits.items()})
    errors = pd.DataFrame({c: f.residuals for c, f in fits.items()})
    covariance = errors.T @ errors / (n - lags - len(beta))
    if np.linalg.matrix_rank(covariance) < k:
        raise ValueError("Singular innovation covariance")
    companion = np.vstack([beta.iloc[1:].to_numpy().T, np.eye(k * (lags - 1), k * lags)])
    radius = float(np.abs(np.linalg.eigvals(companion)).max())
    state = history.iloc[-lags:].to_numpy()[::-1].ravel()
    forecasts = []
    for _ in range(steps):
        state = companion @ state
        state[:k] += beta.iloc[0].to_numpy()
        forecasts.append(state[:k].copy())
    if not np.isfinite(forecasts).all():
        raise ValueError("Nonfinite autoregressive forecast")
    paths = pd.DataFrame(forecasts, index=pd.RangeIndex(1, steps + 1, name="step"), columns=history.columns)
    return Autoregression(beta, errors, covariance, paths, radius, history.index[-1])
