import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from statsmodels.tsa.api import VAR
from qfe_infra.econometrics import (
    autoregression, block_mean_interval, cointegration, diebold_mariano,
    rolling_variance, time_diagnostics, volatility,
)


@pytest.fixture
def series():
    rng = np.random.default_rng(47)
    x = rng.normal(size=(401, 2))
    for i in range(1, len(x)):
        x[i] += np.array([[.6, .2], [-.1, .7]]) @ x[i-1]
    return pd.DataFrame(x * .01, pd.bdate_range("2019", periods=len(x), tz="UTC"), ["x", "y"])


def test_stationarity_and_spread(series):
    d = time_diagnostics(series.x, lags=3)
    assert d.loc["ADF", "p_value"] < .01
    assert d.loc["KPSS", "p_value"] > .05
    assert d.p_value.between(0, 1).all()
    x = series.x.cumsum()
    y = 3 * x + series.y
    fit = cointegration(y, x)
    assert fit.hedge_ratio == pytest.approx(3, abs=.12)
    np.testing.assert_allclose(fit.spread, y - fit.intercept - fit.hedge_ratio * x, atol=1e-12)
    assert fit.p_value < .01 and fit.statistic < fit.critical_values["5%"]
    with pytest.raises(ValueError):
        cointegration(y, x.iloc[::-1])


def test_var_matches_reference_and_univariate_recursion(series):
    fit = autoregression(series, lags=2, steps=5)
    ref = VAR(series).fit(2)
    np.testing.assert_allclose(fit.coefficients, ref.params, atol=1e-12)
    np.testing.assert_allclose(fit.innovation_covariance, ref.sigma_u)
    np.testing.assert_allclose(fit.forecasts, ref.forecast(series.to_numpy()[-2:], 5))
    assert fit.stable
    ar = autoregression(series.x, steps=2)
    intercept, slope = ar.coefficients.x
    assert ar.forecasts.loc[2, "x"] == pytest.approx(intercept + slope * (intercept + slope * series.x.iloc[-1]))


def test_time_prefix_does_not_see_future(series):
    day = series.index[210]
    expected = autoregression(series.iloc[:211], lags=2, steps=3)
    series.iloc[211:] = np.nan
    actual = autoregression(series, lags=2, steps=3, as_of=str(day.date()))
    assert actual.cutoff == day and actual.forecasts.equals(expected.forecasts)
    with pytest.raises(ValueError, match="finite"):
        autoregression(series)
    with pytest.raises(ValueError, match="ordered"):
        time_diagnostics(series.x[::-1])


def test_garch_unit_and_forecast_recursion(series):
    r = series.x
    fit = volatility(r, steps=5, as_of=r.index[-3])
    p = fit.parameters
    assert fit.cutoff == r.index[-3]
    h = p["omega"] + p["alpha"] * r.iloc[-3]**2 + p["beta"] * fit.conditional_variance.iloc[-1]
    for value in fit.forecasts:
        assert value == pytest.approx(h, rel=1e-6)
        h = p["omega"] + p["persistence"] * h
    scaled = volatility(r.iloc[:-2] * 10, steps=5)
    assert scaled.integrated_variance == pytest.approx(100 * fit.integrated_variance, rel=1e-4)


def test_rolling_includes_unlabeled_origin(series):
    r = series.x.iloc[:30].copy()
    first = rolling_variance(r, min_history=10, window=15, steps=3, decay=.8)
    h = r.iloc[-15]**2
    for v in r.iloc[-14:]:
        h = .8 * h + .2 * v**2
    assert first.variance.iloc[-1] == pytest.approx(3 * h)
    assert first.index[-1] == r.index[-1] and first.start.iloc[-1] == r.index[-15]
    r.iloc[-5:] *= 20
    other = rolling_variance(r, min_history=10, window=15, steps=3, decay=.8)
    pd.testing.assert_frame_equal(first.iloc[:-5], other.iloc[:-5])


def test_dm_loss_against_explicit_kernel(series):
    a, b, y = series.x, series.y, series.x.shift(1, fill_value=0)
    out = diebold_mariano(y, a, b, horizon=5)
    d = ((y-a)**2 - (y-b)**2).to_numpy()
    w = np.maximum(0, 1 - np.abs(np.subtract.outer(np.arange(len(d)), np.arange(len(d)))) / 5)
    se = np.sqrt((d-d.mean()) @ w @ (d-d.mean())) / len(d)
    assert out["statistic"] == pytest.approx(d.mean()/se)
    assert diebold_mariano(y, b, a, horizon=5)["statistic"] == pytest.approx(-out["statistic"])
    for bad in [b[::-1], a]:
        with pytest.raises(ValueError):
            diebold_mariano(y, a, bad, horizon=2)


def test_dm_equal_session_weight(series):
    series.index.name = "datetime"
    y = series.rename_axis("symbol", axis=1).stack().iloc[1:]
    sessions = series.index
    out = diebold_mariano(y, 0*y, y/2, horizon=1, loss="absolute", sessions=sessions)
    assert out["difference"] == pytest.approx(y.abs().groupby(level=0).mean().mean() / 2)
    assert out["sessions"] == len(series) and out["observations"] == len(y)
    with pytest.raises(ValueError, match="sessions"):
        diebold_mariano(y.iloc[3:], y.iloc[3:], y.iloc[3:], horizon=1, sessions=sessions)


def test_block_resampling_deterministic(series):
    result = block_mean_interval(series.y, block=7, draws=400, seed=22)
    assert result == block_mean_interval(series.y, block=7, draws=400, seed=22)
    assert result["lower"] < series.y.mean() < result["upper"]
    with pytest.raises(ValueError):
        block_mean_interval(series.y, block=len(series))


@pytest.mark.parametrize("run", [lambda r: volatility(r, steps=0), lambda r: volatility(r, model="bad"),
                                 lambda r: volatility(r * 0), lambda r: volatility(r.iloc[:12]),
                                 lambda r: autoregression(r, lags=300), lambda r: time_diagnostics(r * 0)])
def test_invalid_windows(series, run):
    with pytest.raises(ValueError):
        run(series.x)


@pytest.mark.parametrize("steps", [1, 5, 30])
def test_expanding_ewma_forecast_has_same_seed_at_every_origin(series, steps):
    r = series.x.iloc[:35]
    path = rolling_variance(r, min_history=6, steps=steps)
    for t, row in path.iterrows():
        fit = volatility(r, as_of=t, steps=steps, model="ewma")
        assert row.variance == pytest.approx(fit.integrated_variance, rel=1e-14)
        assert row.start == r.index[0] and row.observations == len(r.loc[:t])
    with pytest.raises(ValueError):
        rolling_variance(r.where(r.index > r.index[5], 0), min_history=6)
