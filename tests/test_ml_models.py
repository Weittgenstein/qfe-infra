import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from qfe_infra.ml import FeatureSpec, build_dataset
from qfe_infra.ml.models import ModelSpec, evaluate, fit_model, select_model
from qfe_infra.factors import FactorEngine
from qfe_infra.universe import MarketPanel


@pytest.fixture
def sample(make_config):
    config = make_config(opens=range(100, 160), symbols=("A", "B"))
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    engine = FactorEngine(panel)
    spec = FeatureSpec(["REV_5", "MOM_20"])
    data = build_dataset(engine, spec, train_end=panel.sessions[29],
                         validation_end=panel.sessions[44])
    return engine, spec, data


@pytest.mark.parametrize("kind", ["linear", "ridge", "lasso", "elastic"])
def test_train_only_scaling_and_selection(sample, kind):
    _, _, data = sample
    candidates = [ModelSpec(kind, alpha=.000001), ModelSpec("ridge", alpha=2)]
    result = select_model(data, candidates, horizon=1)
    x, y = data.samples("train")
    np.testing.assert_allclose(result.model.pipeline[0].mean_, x.mean())
    assert result.known_through == data.split.index[44]
    assert result.validation.selected.sum() == 1
    data.y.loc[data.samples("test")[0].index, 1] = 500
    again = select_model(data, candidates, horizon=1)
    pd.testing.assert_frame_equal(result.validation, again.validation)
    with pytest.raises(ValueError, match="ordered"):
        result.model.predict(x.iloc[:, ::-1])
    with pytest.raises(ValueError, match="aligned"):
        fit_model(candidates[0], x, y[1].iloc[::-1], horizon=1)


def test_error_and_ic(sample):
    x, y = sample[-1].samples("train")
    target = pd.Series(np.arange(len(x)), index=x.index, name=1)
    model = fit_model(ModelSpec("linear"), x, target, horizon=1)
    assert model.predict(x.iloc[:0]).empty
    metrics = evaluate(-target, target, minimum=2)
    assert metrics["ic"] == metrics["rank_ic"] == -1
    assert metrics["mse"] == pytest.approx((4 * target**2).mean())
    assert metrics["r2"] < 0


@pytest.mark.parametrize("kind", ["forest", "boosting"])
def test_nonlinear_reproducible_and_predicts_unlabeled(sample, kind):
    engine, features, data = sample
    spec = ModelSpec(kind, trees=8, depth=2, min_leaf=2, seed=7)
    x, y = data.samples("train")
    first = fit_model(spec, x, y[1], horizon=1)
    again = select_model(data, [spec], horizon=1).model
    assert len(first.pipeline[-1].estimators_) == 8
    latest = features.predict_input(engine, as_of=engine.panel.sessions[-1])
    assert latest.index.intersection(data.y.index).empty
    pd.testing.assert_series_equal(first.predict(latest), again.predict(latest))
    assert len(first.pipeline[-1].feature_importances_) == x.shape[1]


def forecast(sample, **kwargs):
    from qfe_infra.ml.rolling import walk_forward

    engine, features, _ = sample
    days = engine.panel.sessions
    return walk_forward(engine, features, [ModelSpec("ridge")], train_end=days[29],
                        validation_end=days[44], horizon=1, refit_every=5, **kwargs)


def test_walk_forward_embargo_window_and_unlabeled_tail(sample):
    run = forecast(sample, embargo=2, window=6)
    days = sample[0].panel.sessions
    assert run.sessions.equals(days[47:])
    assert run.folds.samples.tolist() == [12, 12, 12]
    assert run.folds.train_end.tolist() == list(days[[42, 47, 52]])
    assert (run.folds.maturity <= run.folds.cutoff).all()
    assert (run.folds.cutoff < run.folds["first"]).all()
    assert run.predictions.index.is_unique
    assert run.predictions.index[-1][0] == days[-1]
    metrics = run.evaluate(sample[0].panel)
    assert metrics["predictions"] == 26 and metrics["paired"] == 22
    with pytest.raises(ValueError, match="mature"):
        forecast(sample, window=1, min_samples=3)


def test_future_shock_does_not_change_earlier_predictions(sample, make_config):
    run = forecast(sample)
    assert run.folds.samples.is_monotonic_increasing
    config = make_config(opens=[*range(100, 155), *range(255, 260)], symbols=("A", "B"))
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    other = forecast((FactorEngine(panel), sample[1], None))
    day = panel.sessions[54]
    pd.testing.assert_frame_equal(run.predictions.loc[:day], other.predictions.loc[:day])
    assert not run.predictions.equals(other.predictions)


def test_forecast_archive_and_audit(sample, tmp_path):
    from qfe_infra.ml.archive import save_forecast
    from qfe_infra.ml.archive import audit_forecast, load_forecast
    from qfe_infra.ml.rolling import Forecast

    run = forecast(sample)
    folder = save_forecast(run, tmp_path)
    with pytest.raises(ValueError, match="trusted"):
        load_forecast(folder)
    restored = load_forecast(folder, trusted=True)
    assert type(restored) is Forecast
    audit_forecast(restored, sample[0])
    restored.predictions.iloc[0, 0] += 1
    with pytest.raises(ValueError, match="Prediction"):
        audit_forecast(restored, sample[0])
    restored.folds.loc[0, "cutoff"] = run.sessions[0]
    with pytest.raises(ValueError, match="fold"):
        audit_forecast(restored, sample[0])
    (folder / "forecast.joblib").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Checksum"):
        load_forecast(folder, trusted=True)
    (folder / "manifest.json").write_text('{"format_version": 0}')
    with pytest.raises(ValueError, match="version"):
        load_forecast(folder, trusted=True)


def test_replay_audited_forecast_only(sample, tmp_path):
    from dataclasses import replace
    from qfe_infra import BacktestConfig
    from qfe_infra.ml.replay import replay_forecast
    from qfe_infra.universe import UniverseChange

    engine = sample[0]
    run = forecast(sample)
    config = BacktestConfig(tmp_path, engine.panel.symbols, alignment="union", max_turnover=.25)
    replay = replay_forecast(config, run, engine, k=1, frequency="daily")
    assert replay.result.fills.timeindex.min() == run.sessions[1]
    assert replay.result.rebalances.datetime.tolist() == list(run.sessions)
    assert replay.targets.unstack().B.eq(0).all()
    assert replay.audit.equity_error.abs().max() < 1e-8
    with pytest.raises(ValueError, match="out-of-sample"):
        replay_forecast(replace(config, start_date=engine.panel.sessions[0]), run, engine, k=1)
    changes = [UniverseChange("A", run.sessions[0], run.sessions[0], member=True)]
    with pytest.raises(ValueError, match="universe"):
        replay_forecast(replace(config, universe_changes=changes), run, engine, k=1)


def test_three_accounts_and_offline_export(sample, tmp_path):
    import re
    from qfe_infra import BacktestConfig
    from qfe_infra.ml.archive import load_forecast
    from qfe_infra.ml.comparison import compare_models, save_model_comparison

    engine = sample[0]
    run = forecast(sample)
    config = BacktestConfig(tmp_path, engine.panel.symbols, alignment="union",
                            slippage_bps=5, max_turnover=.25)
    study = compare_models(config, run, engine, weights={"REV_5": 1}, k=2, frequency="daily")
    assert study.summary.index.tolist() == ["model", "fixed", "benchmark"]
    assert study.daily.index.equals(run.sessions)
    assert study.summary.loc["model", "excess_vs_benchmark"] == 0
    # Identical factor values cannot produce a cross-sectional z-score.
    assert study.summary.at["fixed", "fills"] == 0
    assert study.model.result.metadata["config"] == study.references.strategy.metadata["config"]
    pd.testing.assert_frame_equal(study.model.result.equity, study.references.benchmark.equity)
    folder = save_model_comparison(study, tmp_path, source="<demo>")
    html = (folder / "report.html").read_text()
    assert "&lt;demo&gt;" in html and "样本外" in html
    for link in re.findall(r'href="([^"]+)"', html):
        assert (folder / link).is_file()
    restored = load_forecast(folder / "forecast", trusted=True)
    pd.testing.assert_frame_equal(restored.predictions, run.predictions)


def test_no_oos_candidates_still_replays_cash(make_config):
    from qfe_infra.ml.replay import replay_forecast
    from qfe_infra.universe import UniverseChange
    days = pd.date_range("2024-01-01", periods=60, tz="UTC")
    changes = [UniverseChange("A", days[0], days[0], member=True),
               UniverseChange("A", days[45], days[45], suspended=True)]
    config = make_config(opens=range(100, 160), symbols=("A",), alignment="union",
                         universe_changes=changes)
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list, changes=changes)
    engine = FactorEngine(panel)
    run = forecast((engine, FeatureSpec(["REV_5"]), None))
    assert run.predictions.empty and run.evaluate(panel)["paired"] == 0
    model = replay_forecast(config, run, engine, k=1)
    assert model.targets.eq(0).all() and model.result.fills.empty


def test_reject_custom_future_factor(sample):
    from qfe_infra.factors import Factor
    engine = sample[0]
    engine.registry.register(Factor("FUTURE", ("close",), 1, lambda x: x["close"].shift(-1)))
    with pytest.raises(ValueError, match="prefix audit"):
        forecast((engine, FeatureSpec(["FUTURE"]), None))


def test_training_only_membership_change_invalidates_archive(make_config):
    from qfe_infra.ml.archive import audit_forecast
    from qfe_infra.universe import UniverseChange

    config = make_config(opens=range(100, 160))
    def engine(start):
        changes = [UniverseChange("AAPL", start, start, member=True)]
        return FactorEngine(MarketPanel.from_csv(config.csv_dir, config.symbol_list, changes=changes))

    original = engine("2024-01-01")
    run = forecast((original, FeatureSpec(["REV_5"]), None))
    revised = engine("2024-01-10")
    assert original.panel.metadata == revised.panel.metadata
    with pytest.raises(ValueError, match="Panel"):
        audit_forecast(run, revised)
    with pytest.raises(ValueError, match="panel"):
        run.evaluate(revised.panel)
