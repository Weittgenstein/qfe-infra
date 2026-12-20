"""Freeze risk-price models, update exposures and score subsequent returns."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..econometrics.regression import Regression, ols
from .sample import _partition, _sample
from .two_pass import Exposures, FamaMacBeth, _mean_table, fama_macbeth, rolling_exposures


@dataclass
class PricingEvaluation:
    fit: FamaMacBeth
    conditional_fits: dict[str, Regression]
    exposures: Exposures
    prices: pd.DataFrame
    forecasts: pd.DataFrame
    pricing_errors: pd.DataFrame
    summary: pd.DataFrame


def _predict(betas, prices):
    slopes = prices.loc[:, betas.columns].to_numpy()
    panels = betas.to_numpy().reshape(len(prices), -1, len(betas.columns))
    predicted = np.einsum("tnk,tk->tn", panels, slopes)
    if "const" in prices:
        predicted += prices[["const"]].to_numpy()
    return predicted


def _score(errors, held, lags):
    table = _mean_table(errors, lags).rename(columns={"coefficient": "pricing_error"})
    table["return_rmse"] = np.sqrt(errors.pow(2).mean())
    table["held_out"] = table.index.isin(held)
    summary = table.groupby("held_out").agg(
        assets=("pricing_error", "size"),
        rms_pricing_error=("pricing_error", lambda x: np.sqrt(x.pow(2).mean())),
        return_rmse=("return_rmse", lambda x: np.sqrt(x.pow(2).mean())),
    )
    return table, summary


def evaluate_pricing(excess_returns, factor_returns, *, train_end, holdout, window,
                     states=None, as_of=None, intercept=True, lags=0):
    """One-step evaluation on later dates, separately for training and unseen assets."""
    r, f = _sample(excess_returns, factor_returns, as_of)
    split, held = _partition(r, f, train_end, holdout)
    fit = fama_macbeth(r.drop(columns=list(held)), f, window=window, as_of=train_end,
                        intercept=intercept, lags=lags)
    if len(r) - split <= max(1, fit.lags):
        raise ValueError("Need at least two evaluation dates and more dates than HAC lags")
    # The first forecast uses the window ending exactly at the training cutoff.
    exposures = rolling_exposures(r.iloc[split-window:-1], f.iloc[split-window:-1], window=window)
    days = r.index[split:].rename("datetime")
    coefficients = fit.coefficients
    paths = {"unconditional": pd.DataFrame(
        np.tile(coefficients.mean().to_numpy(), (len(days), 1)), index=days, columns=coefficients.columns)}
    conditional = {}
    if states is not None:
        # State observed at the previous close, never the return realization date.
        _, z = _sample(r, states, r.index[-2])
        training = z.iloc[window-1:split-1].set_axis(coefficients.index)
        future = z.iloc[split-1:].set_axis(days)
        paths["conditional"] = pd.DataFrame(index=days)
        for name, values in coefficients.items():
            model = ols(values, training, cov="hac", lags=fit.lags)
            conditional[name] = model
            paths["conditional"][name] = model.params["const"] + future @ model.params[future.columns]

    predictions = {k: _predict(exposures.betas, prices) for k, prices in paths.items()}
    actual = r.iloc[split:]
    index = pd.MultiIndex.from_product([days, r.columns], names=["datetime", "symbol"])
    forecasts = pd.DataFrame(dict(formation=exposures.windows.index.repeat(r.shape[1]),
                                  held_out=index.get_level_values("symbol").isin(held),
                                  actual=actual.to_numpy().ravel()), index=index)
    errors, summaries = {}, {}
    for model, predicted in predictions.items():
        forecasts[model] = predicted.ravel()
        errors[model], summaries[model] = _score(actual - predicted, held, fit.lags)
    return PricingEvaluation(fit, conditional, exposures, pd.concat(paths, names=["model"]),
                             forecasts, pd.concat(errors, names=["model", "symbol"]),
                             pd.concat(summaries, names=["model"]))
