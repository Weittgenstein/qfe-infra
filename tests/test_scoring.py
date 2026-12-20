import numpy as np
import pandas as pd
import pytest

from qfe_infra.allocation import score_factors
from qfe_infra.factors import Factor, FactorEngine, FactorRegistry
from qfe_infra.universe import MarketPanel


@pytest.fixture
def values():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=2), ["A", "B", "C", "D"]],
        names=["datetime", "symbol"])
    return pd.DataFrame({"X": [1, 2, 3, 500, 9, 9, 9, 9],
                         "Y": [0, 100, 200, 300, 1, np.nan, np.nan, np.nan]}, index=index)


def test_equal_weight_daily_sample_scale_and_mask(values):
    mask = pd.Series([True, True, True, pd.NA] * 2, index=values.index, dtype="boolean")
    result = score_factors(values, eligible=mask)
    assert result.index.equals(values.index)
    assert result.score.iloc[:3].tolist() == [-1, 0, 1]
    assert result.score.iloc[3:].isna().all()
    assert result.factor_count.tolist() == [2, 2, 2, 0, 0, 0, 0, 0]
    assert score_factors(values, eligible=mask & False).score.isna().all()
    assert score_factors(values.iloc[:0]).empty


def test_signed_weights_missing_minimum_and_disabled_factors(values):
    values["Z"] = 123
    weights = {"Z": 0, "Y": -1, "X": 3}
    result = score_factors(values, weights=weights, scale=None)
    assert result.score.iloc[1] == (6 - 100) / 4
    assert result.score.iloc[-1] == 9
    assert result.factor_count.tolist() == [2] * 5 + [1] * 3
    strict = score_factors(values, weights=weights, scale=None, min_factors=2)
    assert strict.score.iloc[5:].isna().all()
    assert strict.attrs["scoring"]["weights"] == weights
    opposite = score_factors(values, weights={"X": 1e308, "Y": -1e308, "Z": 0}, scale=None)
    assert opposite.score.iloc[1] == -49


@pytest.mark.parametrize("options", [
    {"weights": {"X": 1}}, {"weights": {"X": 0, "Y": 0}}, {"weights": [1, 2]},
    {"weights": {"X": 1, "Y": np.inf}}, {"weights": {"X": True, "Y": 1}},
    {"weights": {"X": 1, "Y": 0}, "min_factors": 2}, {"min_factors": True},
    {"min_factors": 0}, {"scale": "invalid"},
])
def test_invalid_scoring(values, options):
    with pytest.raises(ValueError):
        score_factors(values, **options)


def test_future_price_shock_preserves_scores(make_config):
    make_config(symbols=("A",), opens=(10, 11, 12))
    registry = FactorRegistry([Factor("PRICE", ("close",), 1, lambda x: x["close"]),
                               Factor("RETURN", ("returns",), 2, lambda x: x["returns"])])

    def calculate(last, cutoff=None):
        config = make_config(symbols=("B",), opens=(20, 18, last))
        panel = MarketPanel.from_csv(config.csv_dir, ["A", "B"])
        raw = FactorEngine(panel, registry).compute(["PRICE", "RETURN"], as_of=cutoff)
        return score_factors(raw, weights={"PRICE": 2, "RETURN": -1})

    prefix = calculate(19, "2024-01-02")
    full = calculate(19)
    shocked = calculate(2)
    assert prefix.score.notna().all()
    for result in (full, shocked):
        pd.testing.assert_frame_equal(prefix, result.loc[prefix.index])
    assert full.score.iloc[-1] != shocked.score.iloc[-1]
