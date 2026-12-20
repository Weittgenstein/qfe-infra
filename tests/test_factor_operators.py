import numpy as np
import pandas as pd
import pytest

from qfe_infra.factors import operators as op


def frame(values):
    return pd.DataFrame({"Z": values}, index=pd.date_range("2024-01-01", periods=len(values)))


def test_lags_and_changes():
    x = frame([1, 2, np.nan, 4, 0, 8])
    pd.testing.assert_frame_equal(op.delay(x), frame([np.nan, 1, 2, np.nan, 4, 0]))
    pd.testing.assert_frame_equal(op.delta(x, 2), frame([np.nan, np.nan, np.nan, 2, np.nan, 4]))
    pd.testing.assert_frame_equal(op.returns(x), frame([np.nan, 1, np.nan, np.nan, -1, np.nan]))
    assert op.returns(x, 2).iloc[3, 0] == 1


@pytest.mark.parametrize("fn,expected", [
    (op.ts_sum, 8), (op.ts_mean, 8 / 3), (op.ts_std, np.std([4, 1, 3], ddof=1)),
    (op.ts_min, 1), (op.ts_max, 4), (op.ts_argmax, 2), (op.ts_rank, 2 / 3),
    (op.ts_zscore, (3 - 8 / 3) / np.std([4, 1, 3], ddof=1)),
    (op.decay_linear, 15 / 6), (op.ema, 2.75),
])
def test_trailing_windows_require_consecutive_bars(fn, expected):
    x = frame([9, 8, np.nan, 4, 1, 3])
    out = fn(x, 3)
    assert out.iloc[:-1].isna().all().all()
    assert out.iloc[-1, 0] == pytest.approx(expected)
    pd.testing.assert_frame_equal(out.iloc[:-1], fn(x.iloc[:-1], 3))


def test_compounding_and_gaps():
    x = frame([0.1, -0.1, -1, 0, 0.2])
    pd.testing.assert_frame_equal(op.compound_returns(x, 2), frame([np.nan, -0.01, np.nan, np.nan, 0.2]))


def test_argmax_and_rank_ties():
    x = frame([5, 1, 5, 2])
    assert op.ts_argmax(x, 3).iloc[2:, 0].tolist() == [0, 1]
    assert op.ts_rank(x, 3).iloc[2, 0] == pytest.approx(2.5 / 3)


def test_cross_sectional_mask_before_statistics():
    x = pd.DataFrame([[4, 2, 2, 100], [1, 1, 1, np.nan]], columns=list("ZABC"))
    mask = x.lt(100)
    before = x.copy()
    ranked = op.rank(x, eligible=mask)
    assert ranked.iloc[0, :3].tolist() == [1, 0.5, 0.5]
    assert ranked.C.isna().all()
    z = op.zscore(x, eligible=mask)
    np.testing.assert_allclose(z.iloc[0, :3], np.array([2, -1, -1]) / np.sqrt(3))
    assert z.iloc[1].isna().all() and z.C.isna().all()
    pd.testing.assert_frame_equal(x, before)
    with pytest.raises(TypeError, match="boolean"):
        op.rank(x, eligible=x)
    with pytest.raises(ValueError, match="matching"):
        op.zscore(x, eligible=mask.iloc[::-1])


def test_pairs_by_symbol_and_constant_windows():
    x = pd.DataFrame({"Z": [1, 2, 3, 4], "A": [2, 2, 2, 2]})
    y = pd.DataFrame({"Z": [6, 4, 2, np.nan], "A": [1, 2, 3, 4]})
    corr = op.correlation(x, y, 3)
    assert corr.columns.equals(x.columns) and corr.A.isna().all()
    assert corr.Z.iloc[2] == pytest.approx(-1)
    assert np.isnan(corr.Z.iloc[3])
    assert op.ts_zscore(x, 2).A.isna().all()
    assert op.covariance(x, y, 3).iloc[2].tolist() == pytest.approx([-2, 0])
    for fn in (op.correlation, op.covariance):
        with pytest.raises(ValueError, match="matching"):
            fn(x, y.iloc[:, ::-1], 2)


def test_ema_resets_one_symbol_only():
    x = pd.DataFrame({"Z": [1, 3, np.nan, 2, 5], "A": [1, 2, 3, 4, 5]})
    out = op.ema(x, 2)
    assert out.Z.iloc[-1] == pytest.approx(4)
    assert pd.isna(out.Z.iloc[-2])
    pd.testing.assert_series_equal(out.A, x.A.ewm(span=2, adjust=False, min_periods=2).mean())


def test_math_domains():
    x = frame([-4, 0, 4, np.nan])
    pd.testing.assert_frame_equal(op.log(x), frame([np.nan, np.nan, np.log(4), np.nan]))
    pd.testing.assert_frame_equal(op.sign(x), frame([-1, 0, 1, np.nan]))
    pd.testing.assert_frame_equal(op.signed_power(x, 0.5), frame([-2, 0, 2, np.nan]))
    assert np.isnan(op.signed_power(x, -1).iloc[1, 0])
    with pytest.raises(ValueError, match="exponent"):
        op.signed_power(x, np.inf)


@pytest.mark.parametrize("n", [0, -1, True, 1.5])
def test_no_future_lags_or_invalid_windows(n):
    x = frame([1, 2, 3])
    for fn in (op.delay, op.delta, op.returns, op.ts_mean, op.ema):
        with pytest.raises(ValueError, match="window"):
            fn(x, n)


def test_reject_unsafe_matrices():
    with pytest.raises(ValueError, match="increasing"):
        op.delay(frame([1, 2]).iloc[::-1])
    with pytest.raises(ValueError, match="Infinite"):
        op.rank(frame([1, np.inf]))
    with pytest.raises(TypeError, match="numeric"):
        op.rank(frame(["x", "y"]))
    with pytest.raises(ValueError, match="window"):
        op.ts_std(frame([1, 2]), 1)


def test_large_volume_levels_retain_small_variations():
    x = frame([1_000_000_001, 1_000_000_002, 1_000_000_003])
    assert op.correlation(x, x, 3).iloc[-1, 0] == pytest.approx(1)
    assert op.covariance(x, x, 3).iloc[-1, 0] == pytest.approx(1)
    assert op.correlation(x, x, 4).isna().all().all()


def test_pair_stats_across_batch_boundaries():
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(600, 50)))
    y = pd.DataFrame(rng.normal(size=x.shape))
    pd.testing.assert_frame_equal(op.correlation(x, y, 20), x.rolling(20).corr(y))
    pd.testing.assert_frame_equal(op.covariance(x, y, 20), x.rolling(20).cov(y))
