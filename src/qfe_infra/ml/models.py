"""Optional sklearn estimators with strictly ordered inputs and frozen transforms."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..research import daily_metrics


@dataclass(frozen=True)
class ModelSpec:
    kind: str
    alpha: float = 1.
    l1_ratio: float = .5
    trees: int = 100
    depth: int = 3
    min_leaf: int = 5
    seed: int = 42

    def estimator(self):
        if self.kind == "linear":
            return LinearRegression()
        if self.kind == "ridge":
            return Ridge(alpha=self.alpha)
        if self.kind == "lasso":
            return Lasso(alpha=self.alpha, max_iter=10000)
        if self.kind == "elastic":
            return ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=10000)
        if self.kind in ("forest", "boosting"):
            estimator = RandomForestRegressor if self.kind == "forest" else GradientBoostingRegressor
            return estimator(n_estimators=self.trees, max_depth=self.depth,
                             min_samples_leaf=self.min_leaf, random_state=self.seed)
        raise ValueError(f"Unknown model: {self.kind}")


@dataclass
class FittedModel:
    spec: ModelSpec
    horizon: int
    columns: tuple
    pipeline: object

    def predict(self, x):
        if tuple(x.columns) != self.columns or not x.index.is_unique:
            raise ValueError("Expected ordered features and unique prediction keys")
        values = self.pipeline.predict(x) if len(x) else np.empty(0)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite predictions")
        return pd.Series(values, index=x.index, name="prediction")


def fit_model(spec, x, y, *, horizon):
    if (not x.index.equals(y.index) or not x.index.is_unique or not x.columns.is_unique
            or not isinstance(y, pd.Series) or y.name != horizon or x.empty):
        raise ValueError("Expected aligned samples for the requested horizon")
    pipeline = make_pipeline(StandardScaler(), spec.estimator())
    pipeline.fit(x, y)
    return FittedModel(spec, horizon, tuple(x.columns), pipeline)


def evaluate(prediction, target, *, minimum=5):
    """Pool errors by observation and average cross-sectional correlations by day."""
    if not prediction.index.equals(target.index) or prediction.isna().any():
        raise ValueError("Expected aligned predictions and targets")
    if prediction.empty:
        return dict(predictions=0, paired=0, mse=np.nan, r2=np.nan, ic=np.nan, rank_ic=np.nan,
                    ic_days=0)
    daily = daily_metrics(prediction.to_frame("prediction"), target, minimum=minimum)
    error = (prediction - target).pow(2)
    total = (target - target.mean()).pow(2).sum()
    return dict(predictions=len(prediction), paired=int(error.count()), mse=error.mean(),
                r2=1 - error.sum() / total if total > 0 else np.nan,
                ic=daily.ic.mean(), rank_ic=daily.rank_ic.mean(),
                ic_days=int(daily.ic.count()))


@dataclass
class Selection:
    model: FittedModel
    validation: pd.DataFrame
    known_through: pd.Timestamp


def select_model(data, candidates, *, horizon, minimum=5, min_samples=2):
    """Fit on train only. Break validation MSE ties in declared order."""
    x, y = data.samples("train", min_samples=min_samples)
    vx, vy = data.samples("validation")
    rows = []
    best = None
    for spec in candidates:
        model = fit_model(spec, x, y[horizon], horizon=horizon)
        metrics = evaluate(model.predict(vx), vy[horizon], minimum=minimum)
        rows.append(dict(model=repr(spec), **metrics))
        if best is None or metrics["mse"] < best_loss:
            best, best_loss = model, metrics["mse"]
    if best is None:
        raise ValueError("Provide at least one candidate")
    table = pd.DataFrame(rows)
    table["selected"] = table.index == table.mse.idxmin()
    end = data.maturity.loc[data.split.eq("validation"), max(data.y.columns)].max()
    return Selection(best, table, end)
