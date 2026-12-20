"""Train-only panel inference and a separate, frozen OOS forecast comparison."""
from dataclasses import dataclass
from importlib.metadata import version

import pandas as pd

from .._reports import save_tables
from ..factors import audit_factors, builtin
from ..ml import build_dataset
from ..research import forward_returns
from ..universe.membership import session_label
from .evaluation import diebold_mariano
from .panel import factor_regression
from .regression import Regression
from .timeseries import autoregression, time_diagnostics
from .volatility import volatility


@dataclass
class EconomicStudy:
    fixed: Regression
    pooled: Regression
    predictions: pd.DataFrame
    audit: pd.DataFrame
    summary: dict
    series_tests: pd.DataFrame | None = None
    variance_paths: pd.DataFrame | None = None


def run_study(engine, features, *, train_end, validation_end, horizon=5, embargo=0,
              lags=None, evaluate="validation", series_symbol=None):
    """Evaluate one predeclared partition. Forecast candidates never depend on label availability."""
    panel = engine.panel
    train, validation = session_label(train_end), session_label(validation_end)
    if evaluate not in ("validation", "test"):
        raise ValueError("Select validation or test for forecast evaluation")
    if train not in panel.sessions or validation not in panel.sessions:
        raise ValueError("Choose actual session boundaries")
    end = validation if evaluate == "validation" else panel.sessions[-1]
    custom = [n for n in features.names
              if getattr(engine.registry.get(n).formula, "__module__", None) != builtin.__name__]
    if custom and audit_factors(engine, custom, as_of=end)["status"] != "PASS":
        raise ValueError("Custom factors failed prefix audit")
    dataset = build_dataset(engine, features, train_end=train, validation_end=validation,
                            horizons=(horizon,), embargo=embargo, as_of=train)
    fixed = factor_regression(dataset, horizon=horizon, as_of=train, lags=lags)
    pooled = factor_regression(dataset, horizon=horizon, as_of=train, effects="pooled", lags=lags)
    scoring = dataset.split.index[dataset.split.eq(evaluate)]
    # Include the unlabeled tail. The same point-in-time transforms apply at every close.
    grid, _ = features._grid(engine, end)
    candidates = grid.loc[scoring[0]:end].dropna()
    predicted = candidates @ pooled.params.loc[candidates.columns] + pooled.params["const"]
    predictions = predicted.to_frame("prediction")
    predictions["baseline"] = 0.
    # Outcomes enter only after predictions are fixed. All exits must fall inside the block.
    actual = forward_returns(panel, (horizon,), as_of=end)[horizon]
    predictions["actual"] = actual.reindex(predictions.index)
    days = predictions.index.get_level_values("datetime")
    predictions["maturity"] = days.map(dataset.maturity[horizon]).where(days.isin(scoring))
    paired = predictions.loc[days.isin(scoring) & predictions.actual.notna()]
    comparison = diebold_mariano(paired.actual, paired.prediction, paired.baseline,
                                  horizon=horizon, lags=lags, sessions=scoring)
    summary = dict(train_end=train.isoformat(), validation_end=validation.isoformat(),
                   evaluated_through=end.isoformat(), evaluation=evaluate, horizon=horizon,
                   embargo=embargo, scale=features.scale, predictions=len(predictions),
                   factors=[engine.registry.get(n).metadata() for n in features.names],
                   fixed=fixed.diagnostics, pooled=pooled.diagnostics, comparison=comparison,
                   panel=panel.metadata, versions={p: version(p) for p in (
                       "numpy", "pandas", "scipy", "linearmodels", "statsmodels", "arch")})
    study = EconomicStudy(fixed, pooled, predictions, dataset.audit, summary)
    if series_symbol is not None:
        if series_symbol not in panel.symbols:
            raise ValueError("Unknown time-series symbol")
        # The first close has no preceding return. Never splice across interior gaps.
        returns = panel.history("returns", as_of=train)[series_symbol].iloc[1:]
        study.series_tests = time_diagnostics(returns)
        ar = autoregression(returns)
        garch = volatility(returns, steps=horizon)
        ewma = volatility(returns, model="ewma", steps=horizon)
        study.variance_paths = pd.DataFrame({"garch": garch.forecasts, "ewma": ewma.forecasts})
        summary["series"] = dict(symbol=series_symbol, cutoff=train.isoformat(), nobs=len(returns),
                                 ar1_forecast=float(ar.forecasts.iloc[0, 0]), stable=ar.stable,
                                 garch=garch.parameters, ewma=ewma.parameters)
    return study


def save_study(study, root):
    """Publish a new report directory only after every file is complete."""
    tables = {}
    for name in ("fixed", "pooled"):
        fit = getattr(study, name)
        tables[name] = fit.table()
        tables[f"{name}_covariance"] = fit.covariance
    for name in ("predictions", "audit", "series_tests", "variance_paths"):
        frame = getattr(study, name)
        if frame is not None:
            tables[name] = frame
    return save_tables(root, study.summary, tables)
