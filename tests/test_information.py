import numpy as np
import pandas as pd
import pytest

from qfe_infra.economics.information import adverse_selection


def run(signs, informed=.4):
    return adverse_selection(signs, low=80, high=120, prior=.5, informed=informed,
                             as_of=signs.index.max())


def test_learning_zero_profit_and_no_private_information():
    signs = pd.Series([1, -1, -1, 1], index=pd.date_range("2024", periods=4, tz="UTC"))
    path = run(signs)
    assert path.iloc[0].ask == pytest.approx(108)
    assert path.iloc[0].bid == pytest.approx(92)
    assert path.iloc[1].posterior == pytest.approx(.5)
    buy = path.buy_probability
    np.testing.assert_allclose(buy * path.ask + (1-buy) * path.bid, path.value)
    np.testing.assert_allclose(np.where(signs > 0, path.ask, path.bid), 80 + path.posterior*40)
    assert run(signs, 0).spread.eq(0).all()
    assert run(signs, .7).spread.iloc[0] > path.spread.iloc[0]
    signs.iloc[2:] *= -1
    pd.testing.assert_frame_equal(path.iloc[:2], run(signs).iloc[:2])
    assert path.ask.iloc[2] == run(signs).ask.iloc[2]


def test_long_run_of_trades_and_invalid_signs():
    signs = pd.Series([1]*1200 + [-1]*1200, index=pd.date_range("2024", periods=2400, freq="s", tz="UTC"))
    assert run(signs).posterior.iloc[-1] == pytest.approx(.5)
    with pytest.raises(ValueError):
        run(signs, 1)
    with pytest.raises(ValueError):
        run(signs.iloc[::-1])
    signs.iloc[-1] = 0
    with pytest.raises(ValueError):
        run(signs)
    assert len(adverse_selection(signs, low=0, high=1, prior=.5, informed=.2,
                                 as_of=signs.index[-2])) == 2399
