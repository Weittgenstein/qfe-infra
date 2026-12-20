"""Predeclared rolling validation on the registry's training and validation archive."""
from dataclasses import asdict, dataclass
from math import isfinite

import pandas as pd

from ..ml import FeatureSpec
from ..ml.archive import versions
from ..ml.models import ModelSpec, evaluate, fit_model
from ..research import chronological_split, forward_returns
from .factors import FactorTrial
from .multiplicity import block_tests
from .screening import Screen, screen


@dataclass(frozen=True)
class DiscoveryPlan:
    baseline: str = "REV_5"
    horizon: int = 5
    embargo: int = 2
    refit_every: int = 20
    minimum: int = 5
    min_days: int = 20
    threshold: float = .8
    max_features: int = 3
    block_size: int = 10
    draws: int = 999
    test_seed: int = 42
    alpha: float = .05
    ridge: float = 10.
    k: int = 2
    frequency: str = "weekly"
    cash_reserve: float = .05
    slippage_bps: float = 5.

    def __post_init__(self):
        for name in ("horizon", "embargo", "refit_every", "minimum", "min_days",
                     "max_features", "block_size", "draws", "test_seed", "k"):
            low = {"embargo": 0, "test_seed": 0, "minimum": 3}.get(name, 1)
            if type(getattr(self, name)) is not int or getattr(self, name) < low:
                raise ValueError(f"Expected integer {name} of at least {low}")
        if self.block_size < self.horizon:
            raise ValueError("Use blocks at least as long as the return horizon")
        if (not 0 < self.threshold <= 1 or not 0 < self.alpha < 1
                or not isfinite(self.ridge) or self.ridge <= 0):
            raise ValueError("Invalid screening, inference or ridge setting")
        if (self.frequency not in ("daily", "weekly", "monthly")
                or not 0 <= self.cash_reserve < 1 or not 0 <= self.slippage_bps < 10000):
            raise ValueError("Invalid replay settings")

    def protocol(self):
        return dict(kind="rolling_discovery_v1", plan=asdict(self), versions=versions())

    def declare(self, db, panel, search, *, train_end, validation_end,
                hypothesis, source_kind="panel", data_seed=None):
        split = dict(train_end=train_end, validation_end=validation_end, embargo=self.embargo)
        chronological_split(panel.sessions, horizon=self.horizon, **split)
        trials = [FactorTrial(name, self.horizon, "rank", None)
                  for name in (self.baseline, *search.propose())]
        return db.declare(panel, trials, search=search, protocol=self.protocol(), **split,
                          hypothesis=hypothesis, minimum=self.minimum, min_days=self.min_days,
                          source_kind=source_kind, data_seed=data_seed)

    def select(self, engine, names, cutoff):
        return screen(engine, names, baseline=self.baseline, cutoff=cutoff, horizon=self.horizon,
                      minimum=self.minimum, min_days=self.min_days, threshold=self.threshold)

    def features(self, selection):
        return FeatureSpec((self.baseline, *selection.kept[:self.max_features]), scale="rank")


@dataclass
class Validation:
    plan: DiscoveryPlan
    initial: Screen
    tests: pd.DataFrame
    folds: pd.DataFrame
    selections: pd.DataFrame
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    final: Screen

    @property
    def winner(self):
        # Ties retain the smaller model.
        return ("augmented" if self.metrics.at["augmented", "mse"] <
                self.metrics.at["baseline", "mse"] else "baseline")


def read_plan(spec):
    protocol = spec.get("protocol", {})
    if protocol.get("kind") != "rolling_discovery_v1" or "search" not in spec:
        raise ValueError("Expected a registered discovery study")
    plan = DiscoveryPlan(**protocol["plan"])
    if protocol != plan.protocol():
        raise ValueError("Discovery model environment changed")
    names = tuple(t["factor"] for t in spec["trials"])
    if (not names or names[0] != plan.baseline or len(names) != spec["search"]["budget"] + 1
            or len(set(names)) != len(names) or spec["split"]["embargo"] != plan.embargo
            or spec["metrics"]["minimum"] != plan.minimum or spec["min_days"] != plan.min_days
            or any(t != asdict(FactorTrial(n, plan.horizon, "rank", None))
                   for n, t in zip(names, spec["trials"]))):
        raise ValueError("Trial family differs from the discovery protocol")
    return plan, names[1:]


def _fit_pair(engine, plan, features, cutoff, days):
    """Match training rows, prediction keys, ridge penalty and the label horizon."""
    h = plan.horizon
    target = forward_returns(engine.panel, [h], as_of=cutoff)[h].dropna()
    values, _ = features._grid(engine, cutoff)
    train = values.loc[target.index].dropna()
    if len(train) < 2:
        raise ValueError("Insufficient common mature training rows")
    today = pd.concat([features.predict_input(engine, as_of=day) for day in days])
    out = {}
    for label, columns in (("baseline", [plan.baseline]), ("augmented", list(features.names))):
        model = fit_model(ModelSpec("ridge", alpha=plan.ridge), train[columns],
                          target.loc[train.index], horizon=h)
        out[label] = model.predict(today[columns])
    last = train.index.get_level_values("datetime").max()
    calendar = engine.panel.sessions
    maturity = calendar[calendar.get_loc(last) + h + 1]
    return pd.DataFrame(out), dict(samples=len(train), train_end=last, maturity=maturity)


def validate(db, key):
    """Only the archived prefix is accessible. Holdout dates supply no observations."""
    spec, engine = db.inputs(key)
    plan, names = read_plan(spec)
    panel = engine.panel
    split = chronological_split(spec["calendar"], horizon=plan.horizon, **spec["split"])
    validation = split.index[split.eq("validation")]
    selections, forecasts, folds = {}, [], []
    for start in range(0, len(validation), plan.refit_every):
        days = validation[start:start + plan.refit_every]
        cutoff = panel.sessions[panel.sessions.get_loc(days[0]) - plan.embargo - 1]
        selection = plan.select(engine, names, cutoff)
        if start == 0:
            initial = selection
        features = plan.features(selection)
        predictions, fit = _fit_pair(engine, plan, features, cutoff, days)
        fold = len(folds)
        selections[fold] = selection.decisions.assign(
            included=selection.decisions.index.isin(features.names))
        folds.append(dict(fold=fold, cutoff=cutoff, first=days[0], last=days[-1],
                          features=",".join(features.names), **fit))
        forecasts.append(predictions.assign(fold=fold))
    # Score only after all decisions. Unknown future tradability never filters a forecast.
    paired = pd.concat(forecasts)
    end = panel.sessions[-1]
    y = forward_returns(panel, [plan.horizon], as_of=end)[plan.horizon]
    paired["actual"] = y.loc[paired.index]
    if not paired.actual.notna().any():
        raise ValueError("No paired validation targets")
    metrics = pd.DataFrame.from_dict({
        label: evaluate(paired[label], paired.actual, minimum=plan.minimum)
        for label in ("baseline", "augmented")}, orient="index")
    metrics["mse_gain"] = metrics.at["baseline", "mse"] - metrics.mse
    metrics["rank_ic_gain"] = metrics.rank_ic - metrics.at["baseline", "rank_ic"]
    # Confirmatory diagnostics cover every original proposal once, before screening.
    tests = block_tests(initial.daily, block_size=plan.block_size, draws=plan.draws,
                        alpha=plan.alpha, seed=plan.test_seed, min_days=plan.min_days)
    final = plan.select(engine, names, end)
    return Validation(plan, initial, tests, pd.DataFrame(folds).set_index("fold"),
                      pd.concat(selections, names=["fold"]), paired, metrics, final)
