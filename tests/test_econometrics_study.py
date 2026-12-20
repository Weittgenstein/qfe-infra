import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from qfe_infra.econometrics.study import run_study, save_study
from qfe_infra.factors import Factor, FactorEngine
from qfe_infra.ml import FeatureSpec
from qfe_infra.universe import MarketPanel


def engine_at(root, *, gap=False):
    dates = pd.bdate_range("2023-01-02", periods=145, tz="UTC")
    rng = np.random.default_rng(105)
    for symbol in "DCAB":
        prices = 50 + rng.normal(size=len(dates)).cumsum()
        bars = pd.DataFrame(dict(datetime=dates, open=prices, high=prices+1, low=prices-1,
                                 close=prices, volume=100))
        if gap and symbol == "D":
            bars = bars.drop(index=87)
        bars.to_csv(root / f"{symbol}.csv", index=False)
    return FactorEngine(MarketPanel.from_csv(root, list("DCAB"), sessions=dates))


def study(engine, **kwargs):
    days = engine.panel.sessions
    return run_study(engine, FeatureSpec(("MOM_20", "REV_5"), scale="zscore"), train_end=days[79],
                     validation_end=days[114], embargo=2, horizon=5, **kwargs)


def test_default_evaluation_stops_at_validation_and_preserves_live_candidates(tmp_path, monkeypatch):
    engine = engine_at(tmp_path)
    days = engine.panel.sessions
    history = engine.panel.history

    def guard(field, *, as_of):
        assert as_of <= days[114]
        return history(field, as_of=as_of)

    monkeypatch.setattr(engine.panel, "history", guard)
    first = study(engine, series_symbol="A")
    assert first.audit.index.get_level_values(0).max() == days[79]
    assert first.summary["fixed"]["last_maturity"] == days[79].isoformat()
    assert first.summary["comparison"]["sessions"] == 27
    assert first.predictions.index.get_level_values(0).min() == days[82]
    assert first.predictions.actual.isna().sum() == 6 * 4
    assert first.predictions.prediction.notna().all()
    changed = study(engine_at(tmp_path, gap=True))
    key = (days[86], "D")
    assert changed.predictions.loc[key, "prediction"] == first.predictions.loc[key, "prediction"]
    assert np.isnan(changed.predictions.loc[key, "actual"])
    pd.testing.assert_series_equal(first.fixed.params, changed.fixed.params)
    output = save_study(first, tmp_path)
    assert save_study(first, tmp_path) != output
    assert json.loads((output / "summary.json").read_text())["predictions"] == 33 * 4
    assert len(pd.read_csv(output / "variance_paths.csv")) == 5


def test_test_partition_requires_opt_in_and_has_same_frozen_fit(tmp_path):
    engine = engine_at(tmp_path)
    default = study(engine)
    test = study(engine, evaluate="test")
    pd.testing.assert_series_equal(test.pooled.params, default.pooled.params)
    assert test.predictions.index.get_level_values(0).min() == engine.panel.sessions[117]
    assert test.predictions.index.get_level_values(0).max() == engine.panel.sessions[-1]


def test_custom_leak_rejected_before_model_fit(tmp_path):
    engine = engine_at(tmp_path)
    days = engine.panel.sessions
    engine.registry.register(Factor("FUTURE", ("close",), 1, lambda fields: fields["close"].shift(-1)))
    with pytest.raises(ValueError, match="prefix"):
        run_study(engine, FeatureSpec(["FUTURE"]), train_end=days[79], validation_end=days[114])


def test_cli_offline_and_bad_bandwidth(tmp_path):
    command = [sys.executable, "examples/econometric_study.py", "--output-dir", str(tmp_path)]
    run = subprocess.run(command, text=True, capture_output=True, check=True)
    path = Path(run.stdout.strip())
    info = json.loads(path.read_text())
    assert info["evaluation"] == "validation" and info["source"] == "synthetic_seed_42"
    assert (path.parent / "fixed_covariance.csv").exists()
    bad = subprocess.run(command + ["--lags", "1"], text=True, capture_output=True)
    assert bad.returncode and "horizon" in bad.stderr
    assert len(list(tmp_path.iterdir())) == 1
