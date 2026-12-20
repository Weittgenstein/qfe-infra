"""Versioned local artifacts. Only deserialize archives from trusted sources."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn

from .rolling import Forecast, panel_signature


def versions():
    return dict(python=platform.python_version(), sklearn=sklearn.__version__,
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                joblib=joblib.__version__)


def save_forecast(run, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / "archive"
        stage.mkdir()
        joblib.dump(run, stage / "forecast.joblib", compress=3)
        for name in ("predictions", "folds", "validation"):
            getattr(run, name).to_csv(stage / f"{name}.csv")
        checksums = {p.name: sha256(p.read_bytes()).hexdigest() for p in stage.iterdir()}
        manifest = dict(format_version=1, versions=versions(), checksums=checksums,
                        features=asdict(run.features), settings=run.settings)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False),
                                             encoding="utf-8")
        return stage.rename(root / uuid4().hex)


def load_forecast(folder, *, trusted=False):
    """Checksums detect corruption only. Joblib can execute arbitrary code."""
    if trusted is not True:
        raise ValueError("Only open trusted local forecasts")
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format_version"] != 1 or manifest["versions"] != versions():
        raise ValueError("Incompatible forecast version")
    for name in ("forecast.joblib", "predictions.csv", "folds.csv", "validation.csv"):
        if sha256((folder / name).read_bytes()).hexdigest() != manifest["checksums"][name]:
            raise ValueError(f"Checksum mismatch: {name}")
    run = joblib.load(folder / "forecast.joblib")
    if (not isinstance(run, Forecast) or run.settings != manifest["settings"]
            or json.loads(json.dumps(asdict(run.features))) != manifest["features"]):
        raise ValueError("Forecast metadata mismatch")
    return run


def audit_forecast(run, engine):
    """Reproduce every prediction from its archived estimator and historical prefix."""
    settings = run.settings
    days = engine.panel.sessions
    if (settings["panel"] != panel_signature(engine.panel) or settings["factors"] !=
            [engine.registry.get(n).metadata() for n in run.features.names]):
        raise ValueError("Panel or factor versions differ")
    start = days.searchsorted(pd.Timestamp(settings["known_through"]), side="right")
    start += settings["embargo"]
    interval = settings["refit_every"]
    if (not run.sessions.equals(days[start:]) or len(run.models) != len(run.folds)
            or len(run.folds) != len(range(start, len(days), interval))):
        raise ValueError("Invalid forecast calendar")
    expected = []
    for i, model in enumerate(run.models):
        fold = run.folds.loc[i]
        pos = start + i * interval
        block = days[pos:pos + interval]
        if (model.horizon != settings["horizon"] or asdict(model.spec) != settings["selected"]
                or fold["first"] != block[0] or fold["last"] != block[-1]
                or fold.cutoff != days[pos - settings["embargo"] - 1]
                or not fold.train_start <= fold.train_end < fold.maturity <= fold.cutoff
                or days.get_loc(fold.train_end) + model.horizon + 1 != days.get_loc(fold.maturity)):
            raise ValueError(f"Invalid forecast fold {i}")
        for day in block:
            x = run.features.predict_input(engine, as_of=day)
            expected.append(model.predict(x).to_frame().assign(fold=i))
    if not pd.concat(expected).equals(run.predictions):
        raise ValueError("Prediction values or candidate keys differ")
