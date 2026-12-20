import numpy as np
import pandas as pd
import pytest

from qfe_infra.factors import Factor, FactorEngine
from qfe_infra.ml import FeatureSpec
from qfe_infra.universe import MarketPanel, UniverseChange


def test_prediction_uses_close_eligibility_and_no_future_session(make_config):
    config = make_config(symbols=("B", "A"))
    days = pd.date_range("2024-01-01", periods=3, tz="UTC")
    changes = [UniverseChange(s, days[1], days[1], member=True) for s in config.symbol_list]
    changes.append(UniverseChange("A", days[2], days[2], suspended=True))
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list, changes=changes)
    engine = FactorEngine(panel)

    def price(data):
        return data["close"] + np.arange(len(data["close"].columns))

    engine.registry.register(Factor("PRICE", ("close",), 1, price))
    spec = FeatureSpec(["PRICE"], scale="rank")
    assert spec.predict_input(engine, as_of=days[0]).empty
    assert spec.predict_input(engine, as_of=days[1]).PRICE.tolist() == [.5, 1.]
    latest = spec.predict_input(engine, as_of=days[2])
    assert latest.index.tolist() == [(days[2], "B")]
    assert latest.PRICE.tolist() == [1.]
    with pytest.raises(ValueError, match="session"):
        spec.predict_input(engine, as_of="2024-01-04")


@pytest.mark.parametrize("error", ["date", "symbol", "duplicate", "extra", "infinite"])
def test_invalid_feature_grid(make_config, monkeypatch, error):
    config = make_config(symbols=("A", "B"))
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    engine = FactorEngine(panel)
    raw = engine.compute(["REV_5"], eligible_only=False)
    if error == "date":
        raw.index = raw.index.set_levels(raw.index.levels[0] + pd.Timedelta(days=1), level=0)
    elif error == "symbol":
        raw = raw.rename(index={"A": "C"}, level="symbol")
    elif error == "duplicate":
        raw = pd.concat([raw, raw.iloc[:1]])
    elif error == "extra":
        raw["label"] = 1
    else:
        raw.iloc[0, 0] = np.inf
    monkeypatch.setattr(engine, "compute", lambda *args, **kwargs: raw)
    with pytest.raises(ValueError, match="grid|Infinite"):
        FeatureSpec(["REV_5"]).predict_input(engine, as_of=panel.sessions[-1])


@pytest.mark.parametrize("names", [[], ["A", "A"], "A", [1]])
def test_explicit_factor_names(names):
    with pytest.raises(ValueError):
        FeatureSpec(names)
