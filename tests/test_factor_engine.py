import numpy as np
import pandas as pd
import pytest

from qfe_infra.factors import Factor, FactorEngine, FactorRegistry
from qfe_infra.universe import MarketPanel, UniverseChange


@pytest.fixture
def panel(make_config):
    config = make_config(symbols=("ZZ", "AA"), opens=(10, 11, 12, 13))
    changes = [UniverseChange("AA", "2024-01-02", "2024-01-03", member=True)]
    return MarketPanel.from_csv(config.csv_dir, config.symbol_list, changes=changes)


def test_registry_isolated_versioned_and_no_overwrite():
    factor = Factor("PRICE", ("close",), 1, lambda x: x["close"], version=3)
    registry = FactorRegistry([factor])
    assert registry.get("PRICE") is factor
    assert registry.catalog()[0]["version"] == 3
    assert FactorRegistry().catalog() == []
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register(factor)
    with pytest.raises(KeyError, match="Unknown factor"):
        registry.get("UNKNOWN")


@pytest.mark.parametrize("args", [
    ("lower", ("close",), 1), ("A", (), 1), ("A", ("close", "close"), 1),
    ("A", "close", 1), ("A", ("close",), True), ("A", ("close",), 0),
])
def test_bad_definitions(args):
    with pytest.raises(ValueError):
        Factor(*args, formula=lambda x: x)


def test_eligibility_applied_after_history_and_inputs_isolated(panel):
    def mutate(data):
        data["close"].iloc[:, :] = 0
        return data["close"]

    engine = FactorEngine(panel, FactorRegistry([
        Factor("MUTATE", ("close",), 1, mutate),
        Factor("MEAN", ("close",), 3, lambda x: x["close"].rolling(3).mean()),
    ]))
    out = engine.compute(["MUTATE", "MEAN"], as_of="2024-01-03")
    assert out.index.tolist() == [(panel.sessions[2], "AA")]
    assert out.iloc[0].tolist() == [0, 11]
    assert out.attrs["factors"][1]["lookback"] == 3
    assert panel.cross_section("2024-01-01").loc["AA", "close"] == 10
    all_rows = engine.compute(["MEAN"], eligible_only=False)
    assert all_rows.index.equals(panel.to_long(as_of=panel.sessions[-1]).index)
    assert all_rows.MEAN.iloc[:4].isna().all()


@pytest.mark.parametrize("formula,error", [
    (lambda x: x["close"].iloc[::-1], ValueError),
    (lambda x: x["close"].iloc[:, ::-1], ValueError),
    (lambda x: x["close"].iloc[:, 0], ValueError),
    (lambda x: x["close"] * np.inf, ValueError),
    (lambda x: x["close"].astype(str), TypeError),
])
def test_invalid_outputs(panel, formula, error):
    engine = FactorEngine(panel, FactorRegistry([Factor("BAD", ("close",), 1, formula)]))
    with pytest.raises(error, match="BAD"):
        engine.compute(["BAD"])


def test_unknown_field_and_invalid_requests(panel):
    engine = FactorEngine(panel, FactorRegistry([Factor("X", ("unknown",), 1, lambda x: x)]))
    for names in ([], "X", ["X", "X"], ["X"]):
        with pytest.raises(ValueError):
            engine.compute(names)
    with pytest.raises(ValueError, match="No sessions"):
        engine.compute(["X"], as_of="2000-01-01")
