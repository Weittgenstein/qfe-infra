import pandas as pd
import pytest

from qfe_infra.factors import Factor, FactorEngine
from qfe_infra.ml import FeatureSpec, build_dataset
from qfe_infra.research import forward_returns
from qfe_infra.universe import MarketPanel, UniverseChange


def make_engine(make_config, *, shock=False, gap=False, suspended=False):
    days = pd.bdate_range("2024-01-01", periods=30, tz="UTC")
    config = make_config(opens=range(100, 130), dates=days, symbols=("B", "A"))
    path = config.csv_dir / "A.csv"
    bars = pd.read_csv(path)
    prices = ["open", "high", "low", "close", "adj_close"]
    bars[prices] += 100
    if shock:
        bars.loc[6:, prices] *= 2
    if gap:
        bars = bars.drop(index=4)
    bars.to_csv(path, index=False)
    changes = None
    if suspended:
        changes = [UniverseChange(s, days[0], days[0], member=True) for s in config.symbol_list]
        changes.extend([UniverseChange("B", days[3], days[3], suspended=True),
                        UniverseChange("B", days[4], days[4], suspended=False)])
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list, sessions=days, changes=changes)
    engine = FactorEngine(panel)
    engine.registry.register(Factor("PRICE", ("close",), 1, lambda data: data["close"]))
    return engine


def build(engine, spec=FeatureSpec(["PRICE"]), embargo=1):
    days = engine.panel.sessions
    return build_dataset(engine, spec, train_end=days[9], validation_end=days[19],
                         horizons=(3, 1), embargo=embargo)


def test_shared_calendar_and_hand_calculated_targets(make_config):
    engine = make_engine(make_config)
    days = engine.panel.sessions
    data = build(engine)
    assert data.X.index.equals(data.y.index)
    assert data.X.columns.tolist() == ["PRICE"]
    assert data.y.columns.tolist() == [3, 1]
    assert data.split.tolist() == (["train"] * 6 + ["purged"] * 5 + ["validation"] * 5
                                  + ["purged"] * 5 + ["test"] * 5 + ["purged"] * 4)
    assert data.maturity.loc[days[3]].tolist() == [days[7], days[5]]
    assert data.maturity.iloc[-1].isna().all()
    assert data.counts.kept.tolist() == [12, 10, 10]
    assert data.counts.embargo.tolist() == [0, 2, 2]
    assert data.counts.purged.tolist() == [8, 8, 8]
    for name, end in zip(("train", "validation", "test"), days[[9, 19, 29]]):
        x, y = data.samples(name)
        assert x.index.equals(y.index)
        for (day, symbol), price in x.PRICE.items():
            assert price == (100 if symbol == "B" else 200) + days.get_loc(day)
            assert y.loc[(day, symbol)].tolist() == pytest.approx([3/(price+1), 1/(price+1)])
            assert data.maturity.at[day, 3] <= end


def test_prediction_survives_unavailable_future_entry(make_config):
    engine = make_engine(make_config, gap=True, suspended=True)
    days = engine.panel.sessions
    spec = FeatureSpec(["PRICE"])
    data = build(engine, spec)
    for i, symbol in [(2, "B"), (3, "A")]:
        key = (days[i], symbol)
        assert key in spec.predict_input(engine, as_of=days[i]).index
        assert key not in data.X.index
        assert data.audit.at[key, "reason"] == "missing_label"
        assert data.audit.at[(days[i+1], symbol), "reason"] == "ineligible"
    assert data.counts.to_numpy().sum() == 60
    warm = build(engine, FeatureSpec(["MOM_20"]))
    assert warm.counts.at["train", "missing_feature"] > 0
    with pytest.raises(ValueError, match="Insufficient train samples"):
        warm.samples("train")
    with pytest.raises(ValueError, match="Insufficient validation sessions"):
        build(engine, embargo=6)


def test_only_matured_labels_available_at_rolling_cutoff(make_config):
    engine = make_engine(make_config)
    days = engine.panel.sessions
    spec = FeatureSpec(["PRICE", "REV_5"])
    before = build(engine)
    changed = make_engine(make_config, shock=True)
    after = build(changed)
    close = days[5]
    pd.testing.assert_frame_equal(spec.predict_input(engine, as_of=close),
                                  spec.predict_input(changed, as_of=close))
    pd.testing.assert_frame_equal(before.X.loc[:close], after.X.loc[:close])
    x, y = before.samples("train", as_of=close)
    assert x.index.get_level_values("datetime").unique().tolist() == list(days[:2])
    pd.testing.assert_frame_equal(y, after.samples("train", as_of=close)[1])
    assert before.y.at[(days[2], "A"), 3] != after.y.at[(days[2], "A"), 3]
    with pytest.raises(ValueError, match="Insufficient train samples"):
        before.samples("train", as_of=close, min_samples=5)


def test_reject_reordered_labels(make_config, monkeypatch):
    engine = make_engine(make_config)
    monkeypatch.setattr("qfe_infra.ml.dataset.forward_returns",
                        lambda panel, h, **kwargs: forward_returns(panel, h, **kwargs).iloc[::-1])
    with pytest.raises(ValueError, match="exact feature grid"):
        build(engine)


def test_market_wide_gap_does_not_compress_horizons(make_config):
    config = make_config(opens=range(100, 130))
    days = pd.date_range("2024-01-01", periods=30, tz="UTC")
    path = config.csv_dir / "AAPL.csv"
    pd.read_csv(path).drop(index=14).to_csv(path, index=False)
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list, sessions=days)
    engine = FactorEngine(panel)
    spec = FeatureSpec(["REV_5"])
    data = build(engine, spec)
    assert spec.predict_input(engine, as_of=days[14]).empty
    assert data.maturity.at[days[11], 3] == days[15]
    assert data.audit.at[(days[11], "AAPL"), "reason"] == "missing_label"
    assert data.audit.at[(days[14], "AAPL"), "reason"] == "ineligible"
    assert data.audit.at[(days[15], "AAPL"), "reason"] == "missing_feature"


def test_as_of_build_uses_only_prefix_but_keeps_calendar(make_config, monkeypatch):
    engine = make_engine(make_config)
    days = engine.panel.sessions
    complete = build(engine)
    history = engine.panel.history

    def bounded(field, *, as_of):
        assert as_of <= days[15]
        return history(field, as_of=as_of)

    monkeypatch.setattr(engine.panel, "history", bounded)
    data = build_dataset(engine, FeatureSpec(["PRICE"]), train_end=days[9], validation_end=days[19],
                         horizons=(3, 1), embargo=1, as_of=days[15])
    pd.testing.assert_series_equal(data.split, complete.split)
    pd.testing.assert_frame_equal(data.maturity, complete.maturity)
    for a, b in zip(data.samples("validation"), complete.samples("validation", as_of=days[15])):
        pd.testing.assert_frame_equal(a, b)
    assert data.counts.at["test", "kept"] == 0
    assert data.audit.index.get_level_values("datetime").max() == days[15]
    assert data.audit.at[(days[12], "B"), "reason"] == "immature"
