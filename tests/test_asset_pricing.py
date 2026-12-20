import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from qfe_infra.asset_pricing import evaluate_pricing, fama_macbeth, rolling_exposures
from qfe_infra.econometrics import ols


@pytest.fixture
def market():
    rng = np.random.default_rng(124)
    days = pd.bdate_range("2018", periods=400, tz="UTC")
    state = pd.DataFrame({"state": rng.normal(size=len(days))}, index=days)
    factors = pd.DataFrame(rng.normal(0, .01, (len(days), 2)), index=days, columns=["F1", "F2"])
    factors["F1"] += state.state.shift(1, fill_value=0) * .008 + .002
    beta = rng.normal(size=(2, 8))
    r = factors.to_numpy() @ beta + rng.normal(0, .002, (len(days), 8))
    return pd.DataFrame(r, days, list("ABCDEFGH")), factors, state


def test_known_risk_prices_distinct_from_factor_means():
    # Nontraded factors have arbitrary levels. Prices are identified by the asset cross-section.
    days = pd.bdate_range("2020", periods=96, tz="UTC")
    shocks = np.tile([[.02, 0], [0, .01], [-.02, 0], [0, -.01]], (24, 1))
    factors = pd.DataFrame(shocks + [.004, -.003], days, ["F", "G"])
    beta = np.array([[1, 2], [0, 1], [3, -1], [-1, 0]])
    premia = np.array([.001, .002])
    r = pd.DataFrame((premia + shocks) @ beta.T, days, list("ABCD"))
    fit = fama_macbeth(r, factors, window=16, lags=3)
    np.testing.assert_allclose(fit.exposures.betas.loc[days[15]], beta, atol=1e-14)
    np.testing.assert_allclose(fit.exposures.alphas.loc[days[15]], beta @ (premia - [.004, -.003]))
    np.testing.assert_allclose(fit.risk_prices, shocks[16:] + premia, atol=1e-14)
    np.testing.assert_allclose(fit.inference.coefficient, [0, *premia], atol=1e-14)
    np.testing.assert_allclose(fit.residuals, 0, atol=1e-14)
    zero = fama_macbeth(r, factors, window=16, intercept=False)
    pd.testing.assert_frame_equal(zero.coefficients, zero.risk_prices)


def test_both_passes_match_independent_regressions_and_hac(market):
    r, f, _ = market
    fit = fama_macbeth(r, f, window=60, lags=5)
    end = r.index[180]
    assert fit.diagnostics.loc[end, "formation"] == r.index[179]
    assert fit.exposures.windows.loc[r.index[179], "start"] == r.index[120]
    beta = pd.DataFrame({s: ols(r[s].iloc[120:180], f.iloc[120:180]).params for s in r}).T
    np.testing.assert_allclose(fit.exposures.betas.loc[r.index[179]], beta[f.columns])
    ref = ols(r.loc[end], beta[f.columns])
    np.testing.assert_allclose(fit.coefficients.loc[end], ref.params)
    np.testing.assert_allclose(fit.residuals.loc[end], ref.residuals)
    p = fit.risk_prices.F1.to_numpy()
    w = np.maximum(0, 1 - abs(np.subtract.outer(np.arange(len(p)), np.arange(len(p)))) / 6)
    v = (p - p.mean()) @ w @ (p - p.mean()) / (len(p) * (len(p) - 1))
    assert fit.inference.loc["F1", "std_error"] == pytest.approx(np.sqrt(v))


def test_first_pass_uses_formation_close_including_unlabeled_tail(market):
    r, f, _ = market
    last = r.index[150]
    full = rolling_exposures(r, f, window=45)
    r.loc[last:] = f.loc[last:] = np.nan
    prefix = rolling_exposures(r, f, window=45, as_of=r.index[149])
    pd.testing.assert_frame_equal(full.betas.loc[:r.index[149]], prefix.betas)
    assert prefix.windows.index[-1] == r.index[149]


def evaluate(r, f, states, **kwargs):
    return evaluate_pricing(r, f, train_end=r.index[269], window=50, holdout=["G", "H"],
                            states=states, lags=3, **kwargs)


def test_held_out_assets_dates_and_conditional_pricing(market):
    r, f, z = market
    result = evaluate(r, f, z)
    assert list(result.fit.residuals) == list("ABCDEF")
    assert result.fit.coefficients.index[-1] == r.index[269]
    assert result.conditional_fits["F1"].params.state == pytest.approx(.008, abs=.002)
    future = result.forecasts
    assert len(future) == 130 * 8
    day, prev = r.index[270], r.index[269]
    assert future.loc[(day, "H"), "formation"] == prev
    b = ols(r.H.iloc[220:270], f.iloc[220:270]).params[1:]
    expected = np.r_[1., b] @ result.fit.coefficients.mean().to_numpy()
    assert future.loc[(day, "H"), "unconditional"] == pytest.approx(expected)
    for name, values in result.fit.coefficients.items():
        x = np.c_[np.ones(len(values)), z.iloc[49:269]]
        slopes = np.linalg.solve(x.T @ x, x.T @ values.to_numpy())
        assert result.prices.loc[("conditional", day), name] == pytest.approx(
            slopes[0] + slopes[1] * z.loc[prev, "state"])
    errors = (future.actual - future.conditional).unstack()[["G", "H"]]
    held = result.summary.loc[("conditional", True)]
    assert held.assets == 2
    assert held.rms_pricing_error == pytest.approx(np.sqrt(errors.mean().pow(2).mean()))
    assert held.return_rmse == pytest.approx(np.sqrt(errors.pow(2).to_numpy().mean()))
    np.testing.assert_allclose(result.pricing_errors.loc["conditional"].loc[["G", "H"], "pricing_error"],
                               errors.mean())


def test_holdout_cannot_refit_prices_or_change_prior_predictions(market):
    r, f, z = market
    first = evaluate(r, f, z)
    altered = r.copy()
    altered["G"] *= 10
    other = evaluate(altered, f, z)
    pd.testing.assert_frame_equal(first.prices, other.prices)
    pd.testing.assert_frame_equal(first.fit.inference, other.fit.inference)
    day = r.index[305]
    r.loc[day:] *= -2
    f.loc[day:] *= 4
    z.loc[day:] += 3
    later = evaluate(r, f, z)
    pd.testing.assert_frame_equal(first.fit.coefficients, later.fit.coefficients)
    pd.testing.assert_frame_equal(first.forecasts.loc[:day].drop(columns="actual"),
                                  later.forecasts.loc[:day].drop(columns="actual"))
    r.loc[day:] = f.loc[day:] = z.loc[day:] = np.nan
    prefix = evaluate(r, f, z, as_of=r.index[304])
    pd.testing.assert_frame_equal(prefix.forecasts, first.forecasts.loc[:r.index[304]])


def test_pricing_guards(market):
    r, f, z = market
    for bad in (f[::-1], f.iloc[1:], f.assign(F3=f.F1), f.assign(const=1), f.where(f > 0),
                f.set_axis(["F", "F"], axis=1)):
        with pytest.raises(ValueError):
            fama_macbeth(r, bad, window=50)
    with pytest.raises(ValueError, match="UTC"):
        fama_macbeth(r.tz_localize(None), f.tz_localize(None), window=50)
    with pytest.raises(ValueError, match="Rank"):
        fama_macbeth(r.assign(B=r.A, C=r.A, D=r.A).iloc[:, :4], f, window=50)
    for window in [1, 3, True, 399]:
        with pytest.raises(ValueError):
            fama_macbeth(r, f, window=window)
    for held in [[], "AB", ["Z"], ["A", "A"], list("ABCDE")]:
        with pytest.raises(ValueError):
            evaluate_pricing(r, f, train_end=r.index[200], window=50, holdout=held)
    with pytest.raises(ValueError, match="aligned"):
        evaluate(r, f, z.iloc[1:])
