"""Study traded benchmarks and predeclared test assets on a single calendar."""
from dataclasses import dataclass
from importlib.metadata import version

import numpy as np
import pandas as pd

from .._reports import save_tables
from .evaluation import PricingEvaluation, evaluate_pricing
from .moments import LinearSDF, Spanning, factor_spanning, linear_sdf
from .sample import _partition, _sample
from .two_pass import _mean_table


@dataclass
class PricingStudy:
    spanning: Spanning
    kernel: LinearSDF
    euler_products: pd.DataFrame
    euler_errors: pd.DataFrame
    pricing: PricingEvaluation | None
    summary: dict


def run_study(excess_returns, traded_factors, *, train_end, holdout, window=126, lags=5,
              states=None, as_of=None):
    """Use window=None for a moments-only study with a small cross-section."""
    r, f = _sample(excess_returns, traded_factors, as_of)
    split, held = _partition(r, f, train_end, holdout)
    train = r.iloc[:split].drop(columns=list(held))
    benchmarks = f.iloc[:split]
    pricing = None
    if window is not None:
        pricing = evaluate_pricing(r, f, train_end=train_end, holdout=held, window=window,
                                   states=states, lags=lags)
    elif states is not None:
        raise ValueError("Conditional premia require a two-pass study")
    spanning = factor_spanning(train, benchmarks, lags=lags)
    kernel = linear_sdf(train, benchmarks, lags=lags)
    lag = kernel.fit.diagnostics["lags"]
    if len(r) - split <= max(1, lag):
        raise ValueError("Insufficient evaluation dates for Euler error inference")
    products = kernel.evaluate(r.iloc[split:], f.iloc[split:])
    errors = _mean_table(products, lag).rename(columns={"coefficient": "euler_error"})
    errors["held_out"] = errors.index.isin(held)
    summary = dict(
        train_start=r.index[0].isoformat(), train_end=train.index[-1].isoformat(),
        evaluation_start=products.index[0].isoformat(), evaluation_end=r.index[-1].isoformat(),
        train_sessions=split, evaluation_sessions=len(products), train_assets=list(train),
        holdout=list(held), traded_factors=list(f), window=window, lags=lag,
        spanning=spanning.joint_test, gmm=kernel.fit.diagnostics, j_test=kernel.fit.j_test,
        sdf_negative_fraction=float((kernel.sdf < 0).mean()),
        sdf_risk_prices=kernel.risk_prices.to_dict(),
        held_out_euler_rms=float(np.sqrt(errors.loc[errors.held_out, "euler_error"].pow(2).mean())),
        versions={p: version(p) for p in ("numpy", "pandas", "scipy", "statsmodels")},
    )
    if pricing is not None:
        summary.update(fama_macbeth=pricing.fit.risk_prices.mean().to_dict(),
                       pricing_sessions=len(pricing.fit.coefficients),
                       states=[] if states is None else list(states),
                       evaluation=pricing.summary.reset_index().to_dict(orient="records"))
    return PricingStudy(spanning, kernel, products, errors, pricing, summary)


def save_study(study, root):
    """Export the estimates, information dates, held-out predictions and Euler products."""
    kernel = study.kernel
    tables = dict(
        spanning=study.spanning.alphas, spanning_covariance=study.spanning.covariance,
        sdf=kernel.sdf, sdf_parameters=pd.DataFrame(dict(
            factor_mean=kernel.factor_means, first_step=kernel.fit.first_step,
            slope=kernel.fit.params, risk_price=kernel.risk_prices)),
        sdf_covariance=kernel.fit.covariance, sdf_weight=kernel.fit.weight,
        sdf_training_errors=kernel.pricing_errors, euler_products=study.euler_products,
        euler_errors=study.euler_errors,
    )
    pricing = study.pricing
    if pricing is not None:
        fit = pricing.fit
        tables.update(
            risk_price_inference=fit.inference, coefficients=fit.coefficients,
            cross_sections=fit.diagnostics, residuals=fit.residuals,
            forecast_prices=pricing.prices, forecasts=pricing.forecasts,
            pricing_errors=pricing.pricing_errors, pricing_summary=pricing.summary,
        )
        for name, path in (("training", fit.exposures), ("evaluation", pricing.exposures)):
            tables[f"{name}_betas"] = path.betas
            tables[f"{name}_alphas"] = path.alphas
            tables[f"{name}_windows"] = path.windows
        if pricing.conditional_fits:
            fits = {k: v.table() for k, v in pricing.conditional_fits.items()}
            tables["conditional"] = pd.concat(fits, names=["target", "regressor"])
    return save_tables(root, study.summary, tables)
