import numpy as np
import pandas as pd
import pytest

from qfe_infra.factors import preprocess


def sample():
    ix = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=2), list("ABCDEF")],
                                    names=["datetime", "symbol"])
    return pd.DataFrame({"F": [1, 2, 3, 4, 100, np.nan] * 2,
                         "G": [8, 4, 6, 1, 3, 5] * 2}, index=ix)


def test_clip_fill_mask_and_date_isolation():
    x = sample()
    mask = x.G != 1
    out = preprocess(x, eligible=mask, missing="median", scale=None)
    assert out.F.iloc[4] == pytest.approx(2.5 + 3 * 1.4826)
    assert out.F.iloc[5] == 2.5 and out.iloc[3].isna().all()
    assert np.isnan(x.F.iloc[5])
    x.iloc[6:] *= 1000
    pd.testing.assert_frame_equal(out.iloc[:6], preprocess(
        x, eligible=mask, missing="median", scale=None).iloc[:6])


def test_quantile_rank_and_standardization():
    x = sample()
    out = preprocess(x, clip="quantile", limit=.25, scale=None)
    assert out.F.iloc[:5].tolist() == [2, 2, 3, 4, 4]
    assert preprocess(x, clip=None, scale="rank").F.iloc[0] == .2
    x["G"] = 1
    z = preprocess(x)
    assert z.G.isna().all() and np.isnan(z.F.iloc[5])
    assert z.F.iloc[:6].std() == pytest.approx(1)
    assert z.F.iloc[:6].mean() == pytest.approx(0)


def test_neutrality_and_ordered_orthogonalization():
    x = sample().fillna(7)
    sector = pd.Series(list("AAABBB") * 2, index=x.index)
    cap = pd.Series([5, 7, 3, 9, 1, 4] * 2, index=x.index)
    y = preprocess(x, industry=sector, market_cap=cap, orthogonalize=True, clip=None)
    assert y.notna().all().all()
    for _, g in y.groupby(level="datetime"):
        np.testing.assert_allclose(g.groupby(sector).mean(), 0, atol=1e-12)
        np.testing.assert_allclose(g.T @ np.log(cap.loc[g.index]), 0, atol=1e-12)
        assert g.F @ g.G == pytest.approx(0, abs=1e-12)


def test_missing_controls_and_no_residual_degrees_of_freedom():
    x = sample()
    cap = pd.Series([0, -1, np.nan, 2, 3, 4] * 2, index=x.index)
    y = preprocess(x, market_cap=cap)
    assert y.iloc[:3].isna().all().all()
    assert y.F.isna().all()
    with pytest.raises(ValueError, match="match"):
        preprocess(x, market_cap=cap.iloc[::-1])
    with pytest.raises(ValueError, match="exposures"):
        preprocess(x, market_cap=cap, scale="rank")


def test_default_keeps_all_missing_and_rejects_bad_input():
    x = sample()
    x["G"] = np.nan
    assert preprocess(x).G.isna().all()
    with pytest.raises(ValueError, match="Quantile"):
        preprocess(x, clip="quantile", limit=.6)
    with pytest.raises(TypeError):
        preprocess(x, eligible=x.F)
    with pytest.raises(ValueError, match="unique"):
        preprocess(pd.concat([x, x]))


def test_unavailable_long_lookback_does_not_erase_other_factors():
    x = sample()
    x["F"] = np.nan
    out = preprocess(x, orthogonalize=True)
    assert out.F.isna().all() and out.G.notna().all()
