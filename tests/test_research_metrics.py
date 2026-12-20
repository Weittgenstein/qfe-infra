import numpy as np
import pandas as pd
import pytest

from qfe_infra.research import daily_metrics, stability, summarize


def sample():
    idx = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=3), list("ABCD")],
                                     names=["datetime", "symbol"])
    values = pd.DataFrame({"F": [1, 2, 3, 4]*2 + [4, 3, 2, 1], "C": 5.0}, index=idx)
    return values, pd.Series([.1, .2, .3, .4] * 3, index=idx)


def test_ic_groups_and_nonannualized_icir():
    x, y = sample()
    daily = daily_metrics(x, y, groups=2, minimum=4)
    f = daily.xs("F", level="factor")
    assert f.ic.tolist() == pytest.approx([1, 1, -1])
    assert f.Q1.tolist() == pytest.approx([.15, .15, .35])
    assert f.spread.tolist() == pytest.approx([.2, .2, -.2])
    summary = summarize(daily)
    assert summary.loc["F", "rank_icir"] == pytest.approx(np.mean([1, 1, -1])/np.std([1, 1, -1], ddof=1))
    assert summary.loc["F", "rank_ic_positive"] == pytest.approx(2/3)
    assert summary.loc["C", "ic_days"] == 0 and np.isnan(summary.loc["C", "icir"])
    assert np.isnan(summary.loc["C", "spread"])


def test_ties_missing_forward_and_pairwise_ranks():
    x, y = sample()
    x.iloc[:4, 0] = [1, 1, 2, 3]
    y.iloc[2] = np.nan
    daily = daily_metrics(x, y, groups=2, minimum=3)
    row = daily.iloc[0]
    assert row.paired == 3 and row.available == 4
    assert row.rank_ic == pytest.approx(np.corrcoef([1.5, 1.5, 3], [1, 2, 3])[0, 1])
    assert pd.isna(row.Q2) and pd.isna(row.spread)
    assert row.Q1 == pytest.approx(.15)
    assert pd.isna(daily_metrics(x, y, groups=2, minimum=4).iloc[0].ic)
    with pytest.raises(ValueError, match="index"):
        daily_metrics(x, y.iloc[::-1])


def test_turnover_includes_entering_and_departing_names():
    x, _ = sample()
    s = stability(x, groups=2, minimum=3).xs("F", level="factor")
    assert pd.isna(s.iloc[0].turnover_Q2)
    assert s.turnover_Q2.iloc[1:].tolist() == [0, 1]
    assert s.rank_persistence.iloc[1:].tolist() == pytest.approx([1, -1])
    x.iloc[7, 0] = np.nan
    assert stability(x, groups=2, minimum=2).iloc[2].turnover_Q2 == pytest.approx(.5)
