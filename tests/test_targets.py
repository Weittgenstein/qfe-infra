import numpy as np
import pandas as pd
import pytest

from qfe_infra.allocation import top_k_weights


@pytest.fixture
def scores():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=3), ["ZZ", "BB", "AA"]],
        names=["datetime", "symbol"])
    return pd.Series([2, 3, 2, np.nan, np.nan, -1, np.nan, np.nan, np.nan], index=index)


def test_ties_and_cash_across_changing_universe(scores):
    result = top_k_weights(scores, 2, cash_reserve=.2, max_weight=.5)
    assert result.index.equals(scores.index)
    assert result.tolist() == [0, .4, .4, 0, 0, .5, 0, 0, 0]
    cash = 1 - result.groupby(level="datetime").sum()
    assert cash.tolist() == pytest.approx([.2, .5, 1])
    reverse = top_k_weights(scores[::-1], 2, cash_reserve=.2, max_weight=.5)
    pd.testing.assert_series_equal(reverse[::-1], result)


def test_fewer_than_k_and_unspecified_rows(scores):
    partial = scores.iloc[[0, 2, 5]]
    result = top_k_weights(partial, 4)
    assert result.index.equals(partial.index)
    assert result.tolist() == [.5, .5, 1]
    assert top_k_weights(scores.iloc[:0], 1).empty
    assert top_k_weights(scores, 2, cash_reserve=1).eq(0).all()
    assert top_k_weights(scores, 2, max_weight=0).eq(0).all()


@pytest.mark.parametrize("options", [
    {"k": 0}, {"k": 1.5}, {"k": True}, {"k": 1, "cash_reserve": np.nan},
    {"k": 2, "cash_reserve": -.1}, {"k": 2, "max_weight": 1.01},
    {"k": 2, "max_weight": True},
])
def test_invalid_settings(scores, options):
    with pytest.raises(ValueError):
        top_k_weights(scores, **options)


def test_invalid_scores(scores):
    with pytest.raises(ValueError, match="unique"):
        top_k_weights(scores.iloc[[0, 0]], 1)
    with pytest.raises(ValueError, match="Infinite"):
        top_k_weights(scores.fillna(np.inf), 1)
    with pytest.raises(TypeError):
        top_k_weights(scores.to_frame(), 1)


def test_full_grid_excludes_suspended_stock_and_retains_empty_day(make_config):
    from qfe_infra.allocation import score_factors
    from qfe_infra.factors import Factor, FactorEngine, FactorRegistry
    from qfe_infra.universe import MarketPanel, UniverseChange

    changes = []
    for symbol, price in (("A", 10), ("B", 20), ("C", 30)):
        config = make_config(symbols=(symbol,), opens=(price,) * 3)
        changes.append(UniverseChange(symbol, "2024-01-01", "2024-01-01", member=True))
        day = "2024-01-02" if symbol == "C" else "2024-01-03"
        changes.append(UniverseChange(symbol, day, day, suspended=True))
    panel = MarketPanel.from_csv(config.csv_dir, ["A", "B", "C"], changes=changes)
    registry = FactorRegistry([Factor("PRICE", ("close",), 1, lambda x: x["close"])])
    raw = FactorEngine(panel, registry).compute(["PRICE"], eligible_only=False)
    eligible = panel.to_long(as_of=panel.sessions[-1]).eligible
    scores = score_factors(raw, eligible=eligible)
    targets = top_k_weights(scores.score, 1)
    assert targets.tolist() == [0, 0, 1, 0, 1, 0, 0, 0, 0]
