import numpy as np
import pandas as pd
import pytest

from qfe_infra.performance import create_drawdowns, create_sharpe_ratio


def test_relative_drawdown_including_first_decline_and_recovery():
    series = pd.Series([1.0, 0.9, 0.95, 1.1, 0.99])
    drawdown, max_dd, duration = create_drawdowns(series)
    assert drawdown.tolist() == pytest.approx([0, 0.1, 0.05, 0, 0.1])
    assert max_dd == pytest.approx(0.1)
    assert duration == 2


def test_sharpe_sample_std_and_explicit_frequency():
    returns = [0.01, -0.02, 0.03]
    expected = np.sqrt(252) * np.mean(returns) / np.std(returns, ddof=1)
    assert create_sharpe_ratio(returns, 252) == pytest.approx(expected)
    assert create_sharpe_ratio([0, 0, 0]) is None
    assert create_sharpe_ratio([0.01]) is None
    assert create_sharpe_ratio([]) is None


def test_bad_metrics_input_rejected():
    with pytest.raises(ValueError):
        create_drawdowns([1, float("nan")])
    with pytest.raises(ValueError):
        create_drawdowns([])
    with pytest.raises(ValueError):
        create_sharpe_ratio([0, float("inf")])

