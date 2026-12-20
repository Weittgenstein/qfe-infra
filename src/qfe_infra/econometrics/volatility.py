"""Variance forecasts for decimal returns. Conditional variances are per session."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model

from .timeseries import _prefix


@dataclass
class Volatility:
    parameters: dict
    conditional_variance: pd.Series
    forecasts: pd.Series
    cutoff: object

    @property
    def integrated_variance(self):
        return float(self.forecasts.sum())


def volatility(returns, *, model="garch", steps=1, as_of=None, decay=.94):
    """Zero-mean Gaussian GARCH(1,1) or EWMA. Fit and forecast at one cutoff."""
    r = _prefix(returns, as_of)
    if not isinstance(r, pd.Series) or len(r) < 2 or r.nunique() < 2:
        raise ValueError("Expected nonconstant decimal return series")
    if type(steps) is not int or steps < 1:
        raise ValueError("Invalid forecast steps")
    if model == "ewma":
        if not 0 < decay < 1:
            raise ValueError("Decay must be strictly between zero and one")
        updated = r.pow(2).ewm(alpha=1 - decay, adjust=False).mean()
        conditional = updated.shift(1)
        forecast = np.full(steps, updated.iloc[-1])
        params = dict(decay=decay)
    elif model == "garch":
        if len(r) < 50:
            raise ValueError("GARCH needs at least 50 observations")
        # Normalize internally for numerical conditioning. Convert omega and variances back.
        scale = float(r.std(ddof=0))
        fit = arch_model(r / scale, mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(
            disp="off", show_warning=False)
        if fit.convergence_flag:
            raise ValueError("GARCH optimizer failed to converge")
        omega, alpha, beta = map(float, fit.params)
        params = dict(omega=omega * scale**2, alpha=alpha, beta=beta, persistence=alpha + beta)
        conditional = fit.conditional_volatility.pow(2) * scale**2
        forecast = fit.forecast(horizon=steps, reindex=False).variance.iloc[-1].to_numpy() * scale**2
    else:
        raise ValueError("Expected ewma or garch model")
    if not np.isfinite(forecast).all() or np.min(forecast) < 0:
        raise ValueError("Invalid variance forecast")
    path = pd.Series(forecast, index=pd.RangeIndex(1, steps + 1, name="step"), name="variance")
    return Volatility(params, conditional.rename("conditional_variance"), path, r.index[-1])


def rolling_variance(returns, *, min_history, window=None, model="ewma", steps=1, decay=.94):
    """Forecast from every eligible close, including the final unlabeled observation."""
    r = _prefix(returns, None)
    if (not isinstance(r, pd.Series) or type(min_history) is not int or not 2 <= min_history <= len(r)
            or (window is not None and (type(window) is not int or window < min_history))):
        raise ValueError("Invalid history or rolling window")
    rows = []
    for end in range(min_history, len(r) + 1):
        sample = r.iloc[0 if window is None else max(0, end - window):end]
        fit = volatility(sample, model=model, steps=steps, decay=decay)
        rows.append(dict(as_of=fit.cutoff, start=sample.index[0], observations=len(sample),
                         horizon=steps, variance=fit.integrated_variance))
    return pd.DataFrame(rows).set_index("as_of")
