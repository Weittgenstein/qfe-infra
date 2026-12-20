"""Expanding or sliding window forecasts after a single validation search."""

from dataclasses import asdict, dataclass
from hashlib import sha256

import pandas as pd

from ..factors import audit_factors, builtin
from ..research import chronological_split, forward_returns
from .dataset import build_dataset
from .features import FeatureSpec
from .models import FittedModel, evaluate, fit_model, select_model


def panel_signature(panel):
    """Bind the source hashes to the actual session grid and historical universe."""
    digest = sha256()
    for field in ("member", "suspended", "delisted", "eligible"):
        frame = panel.history(field, as_of=panel.sessions[-1])
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return dict(metadata=panel.metadata, symbols=list(panel.symbols), masks=digest.hexdigest())


@dataclass
class Forecast:
    features: FeatureSpec
    models: list[FittedModel]
    folds: pd.DataFrame
    predictions: pd.DataFrame
    sessions: pd.DatetimeIndex
    validation: pd.DataFrame
    settings: dict

    def evaluate(self, panel, *, minimum=5):
        if panel_signature(panel) != self.settings["panel"]:
            raise ValueError("Evaluation panel differs from forecast inputs")
        horizon = self.models[0].horizon
        prediction = self.predictions.prediction
        actual = forward_returns(panel, [horizon])[horizon].loc[prediction.index]
        return evaluate(prediction, actual, minimum=minimum)


def walk_forward(engine, features, candidates, *, train_end, validation_end, horizon,
                 refit_every=20, window=None, embargo=0, min_samples=2, minimum=5):
    """Freeze hyperparameters before OOS. Refit using strictly earlier matured labels."""
    if type(refit_every) is not int or refit_every < 1:
        raise ValueError("Expected a positive refit interval")
    if window is not None and (type(window) is not int or window < 1):
        raise ValueError("Expected a positive training window")
    custom = [n for n in features.names
              if getattr(engine.registry.get(n).formula, "__module__", None) != builtin.__name__]
    if custom and audit_factors(engine, custom)["status"] != "PASS":
        raise ValueError("Custom factors failed historical prefix audit")
    data = build_dataset(engine, features, train_end=train_end, validation_end=validation_end,
                         horizons=[horizon], embargo=embargo)
    selection = select_model(data, candidates, horizon=horizon, minimum=minimum,
                             min_samples=min_samples)
    return refit_frozen(engine, features, selection.model.spec, train_end=train_end,
                        validation_end=validation_end, known_through=selection.known_through,
                        validation=selection.validation, horizon=horizon, refit_every=refit_every,
                        window=window, embargo=embargo, min_samples=min_samples, minimum=minimum)


def refit_frozen(engine, features, spec, *, train_end, validation_end, known_through,
                 validation, horizon, refit_every, embargo, window=None, min_samples=2, minimum=5):
    """Refit one already selected specification without re-running validation."""
    panel = engine.panel
    days = panel.sessions
    split = chronological_split(days, train_end=train_end, validation_end=validation_end,
                                horizon=horizon, embargo=embargo)
    first = days.get_loc(split.index[split.eq("test")][0])
    if (days[first - embargo - 1] != known_through or type(refit_every) is not int
            or refit_every < 1 or type(min_samples) is not int or min_samples < 1
            or (window is not None and (type(window) is not int or window < 1))):
        raise ValueError("Invalid frozen forecast calendar")
    predictions, folds, models = [], [], []
    for start in range(first, len(days), refit_every):
        fold = len(models)
        block = days[start:start + refit_every]
        cutoff = days[start - embargo - 1]
        # Earlier OOS observations may enter later fits only after their exits.
        labels = forward_returns(panel, [horizon], as_of=cutoff)[horizon].dropna()
        values, _ = features._grid(engine, cutoff)
        x = values.loc[labels.index].dropna()
        if window is not None:
            last = start - embargo - 1 - horizon - 1
            x = x.loc[days[max(0, last - window + 1)]:]
        if len(x) < min_samples:
            raise ValueError(f"Insufficient mature samples at {cutoff}: {len(x)}")
        model = fit_model(spec, x, labels.loc[x.index], horizon=horizon)
        models.append(model)
        signal = x.index.get_level_values("datetime")
        folds.append(dict(fold=fold, train_start=signal.min(), train_end=signal.max(),
                          maturity=days[days.get_loc(signal.max()) + horizon + 1], cutoff=cutoff,
                          samples=len(x), first=block[0], last=block[-1]))
        for day in block:
            today = features.predict_input(engine, as_of=day)
            predictions.append(model.predict(today).to_frame().assign(fold=fold))
    settings = dict(train_end=str(train_end), validation_end=str(validation_end),
                    selected=asdict(spec), horizon=horizon, refit_every=refit_every,
                    embargo=embargo, window=window, min_samples=min_samples, minimum=minimum,
                    known_through=known_through.isoformat(),
                    factors=[engine.registry.get(n).metadata() for n in features.names],
                    panel=panel_signature(panel))
    return Forecast(features, models, pd.DataFrame(folds).set_index("fold"),
                    pd.concat(predictions), days[first:], validation, settings)
