from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qfe_infra.experiments import FactorTrial, Registry, SearchSpace
from qfe_infra.experiments.discovery import DiscoveryPlan, validate
from qfe_infra.ml import FeatureSpec
from qfe_infra.ml.models import ModelSpec, fit_model
from qfe_infra.research import forward_returns
from qfe_infra.research.demo import demo
from qfe_infra.universe import MarketPanel


@pytest.fixture
def setup(tmp_path):
    panel = demo(tmp_path, count=7, periods=120, seed=77)
    db = Registry(tmp_path / "db")
    plan = DiscoveryPlan(horizon=2, min_days=10, refit_every=9, max_features=2)
    args = dict(train_end=panel.sessions[60], validation_end=panel.sessions[93],
                hypothesis="Increment beyond reversal", data_seed=77, source_kind="synthetic")
    return panel, db, plan, SearchSpace(budget=5), args


def test_predeclared_validation_is_paired_and_mature(setup, monkeypatch):
    panel, db, plan, search, args = setup
    original = MarketPanel.history

    def guard(self, field, *, as_of):
        assert as_of <= args["validation_end"]
        return original(self, field, as_of=as_of)

    monkeypatch.setattr(MarketPanel, "history", guard)
    key = plan.declare(db, panel, search, **args)
    assert replace(plan, ridge=20).declare(db, panel, search, **args) != key
    study = validate(db, key)
    assert study.initial.cutoff == args["train_end"]
    assert study.final.cutoff == args["validation_end"]
    assert list(study.tests.index) == list(search.propose())
    assert len(study.selections) == len(study.folds) * search.budget
    assert len(study.folds) == 4
    assert (study.folds.maturity <= study.folds.cutoff).all()
    assert study.predictions.index.get_level_values("datetime").max() == panel.sessions[90]
    _, engine = db.inputs(key)
    for fold, row in study.folds.iterrows():
        assert panel.sessions.get_loc(row["first"]) - panel.sessions.get_loc(row.cutoff) == 3
        cols = row.features.split(",")
        expected = plan.select(engine, tuple(search.propose()), row.cutoff)
        assert tuple(cols[1:]) == expected.kept[:plan.max_features]
        features = FeatureSpec(tuple(cols), scale="rank")
        y = forward_returns(engine.panel, [2], as_of=row.cutoff)[2].dropna()
        x = features._grid(engine, row.cutoff)[0].loc[y.index].dropna()
        model = fit_model(ModelSpec("ridge", alpha=10.), x, y.loc[x.index], horizon=2)
        first = features.predict_input(engine, as_of=row["first"])
        np.testing.assert_allclose(study.predictions.augmented.loc[first.index], model.predict(first))
    diffs = study.predictions[["baseline", "augmented"]].sub(study.predictions.actual, axis=0)
    pd.testing.assert_series_equal(study.metrics.mse, diffs.pow(2).mean(), check_names=False)
    assert study.winner == study.metrics.mse.idxmin()


def test_future_revision_does_not_change_selection_or_earlier_forecasts(setup, tmp_path):
    panel, db, plan, search, args = setup
    before = validate(db, plan.declare(db, panel, search, **args))
    path = tmp_path / "DEMO00.csv"
    bars = pd.read_csv(path)
    for start in (94, 76):
        bars.loc[start:, ["open", "high", "low", "close"]] *= 2
        bars.to_csv(path, index=False)
        revised = MarketPanel.from_csv(tmp_path, panel.symbols)
        after = validate(db, plan.declare(db, revised, search, **args))
        pd.testing.assert_frame_equal(before.tests, after.tests)
        if start == 94:
            pd.testing.assert_frame_equal(before.final.decisions, after.final.decisions)
            pd.testing.assert_frame_equal(before.predictions, after.predictions)
        else:
            pd.testing.assert_frame_equal(before.selections.loc[0], after.selections.loc[0])
            pd.testing.assert_frame_equal(before.predictions.loc[:panel.sessions[72]],
                                          after.predictions.loc[:panel.sessions[72]])


def test_no_survivor_retains_baseline_and_protocol_is_required(setup):
    panel, db, plan, search, args = setup
    study = validate(db, replace(plan, min_days=200).declare(db, panel, search, **args))
    assert not study.final.kept and not study.tests.testable.any()
    assert study.winner == "baseline"
    assert (study.metrics.mse_gain == 0).all()
    with pytest.raises(ValueError, match="registered discovery"):
        validate(db, db.declare(panel, [FactorTrial("REV_5")], **args))
    for options in (dict(minimum=2), dict(block_size=1), dict(max_features=0), dict(ridge=-1)):
        with pytest.raises(ValueError):
            replace(plan, **options)


def test_frozen_selection_replays_without_searching_again(setup, tmp_path, monkeypatch):
    import json

    from qfe_infra.experiments.holdout import freeze, open_holdout
    from qfe_infra.ml.archive import load_forecast

    panel, db, plan, search, args = setup
    key = plan.declare(db, panel, search, **args)
    with pytest.raises(ValueError, match="Freeze validation"):
        open_holdout(db, key, panel, tmp_path)
    with monkeypatch.context() as m:
        original = MarketPanel.history

        def guard(self, field, *, as_of):
            assert as_of <= args["validation_end"]
            return original(self, field, as_of=as_of)

        m.setattr(MarketPanel, "history", guard)
        folder = freeze(db, key)
    frozen = json.loads((folder / "summary.json").read_text())
    assert len(db.history(key)) == 2 * (search.budget + 1)
    assert frozen["audit"]["status"] == "PASS"
    assert len(frozen["models"]["augmented"]) > 1
    assert frozen["winner"] == pd.read_csv(folder / "validation.csv", index_col=0).mse.idxmin()
    monkeypatch.setattr(DiscoveryPlan, "select", lambda *a: pytest.fail("unexpected reselection"))
    assert freeze(db, key) == folder
    report = open_holdout(db, key, panel, tmp_path)
    summary = json.loads((report / "summary.json").read_text())
    assert summary["winner"] == frozen["winner"]
    assert summary["experiment_id"] == key
    for label in ("baseline", "augmented"):
        account = report / label
        assert pd.read_csv(account / "audit.csv").equity_error.abs().max() < 1e-8
        run = load_forecast(account / "forecast", trusted=True)
        assert run.features.names == tuple(frozen["models"][label])
        assert run.sessions.equals(panel.sessions[96:])
        assert (run.folds.maturity <= run.folds.cutoff).all()
        assert (run.folds.cutoff < run.folds["first"]).all()
        assert run.predictions.index.get_level_values("datetime").max() == panel.sessions[-1]
        orders = pd.read_csv(account / "orders.csv", index_col="order_id")
        fills = pd.read_csv(account / "fills.csv", index_col="order_id")
        assert not fills.empty and (orders.loc[fills.index, "datetime"] < fills.timeindex).all()
    assert pd.read_csv(report / "paired.csv").actual.tail(len(panel.symbols)).isna().all()


def test_holdout_rejects_changed_source_and_tampering(setup, tmp_path):
    from qfe_infra.experiments.holdout import freeze, open_holdout

    panel, db, plan, search, args = setup
    key = plan.declare(db, panel, search, **args)
    folder = freeze(db, key)
    panel.metadata["min_history"] += 1
    with pytest.raises(ValueError, match="source differs"):
        open_holdout(db, key, panel, tmp_path)
    panel.metadata["min_history"] -= 1
    (folder / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        open_holdout(db, key, panel, tmp_path)
    assert not (db.root / "holdouts").exists()


def test_snapshot_second_resolution_matches_microsecond_archive(setup, tmp_path):
    from qfe_infra.experiments.holdout import _bind_panel

    panel, db, plan, search, args = setup
    source = MarketPanel.from_csv(tmp_path, panel.symbols, sessions=panel.sessions.as_unit("s"))
    key = plan.declare(db, source, search, **args)
    spec, archived = db.inputs(key)
    assert archived.panel.sessions.unit == "us"
    _bind_panel(source, spec, archived.panel, (plan.baseline, *search.propose()))
    source._fields["tradable"].iloc[10, 0] = False
    with pytest.raises(ValueError, match="prefix changed"):
        _bind_panel(source, spec, archived.panel, (plan.baseline,))


def test_discovery_cli_default_stops_before_holdout(tmp_path):
    import json
    from pathlib import Path
    import subprocess
    import sys

    command = [sys.executable, "examples/discover_factors.py", "--output-dir", str(tmp_path),
               "--budget", "2", "--refit-every", "60"]
    output = subprocess.run(command, check=True, text=True, capture_output=True)
    path = Path(output.stdout.strip())
    assert path.name == "summary.json"
    assert json.loads(path.read_text())["declaration"]["source_kind"] == "synthetic"
    assert (path.parent / "tests.csv").exists()
    assert not (tmp_path / "holdouts").exists()
