import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from qfe_infra.asset_pricing import factor_spanning, linear_sdf
from qfe_infra.econometrics import linear_gmm


def kernel(n, lags):
    distance = abs(np.subtract.outer(np.arange(n), np.arange(n)))
    return np.maximum(0, 1 - distance / (lags + 1))


def test_two_step_gmm_against_direct_weight_sandwich_and_j():
    rng = np.random.default_rng(329)
    n = 220
    b = rng.normal(size=(n, 4, 2)) + [[1, 3], [2, 1], [3, 1], [1, 2]]
    a = b @ [1.2, -1.5] + rng.normal(size=(n, 4)) * [1, 3, 2, 1]
    a[:, 0] += .5
    cols = list("ABCD")
    loads = {key: pd.DataFrame(values, columns=cols) for key, values in zip("xy", np.moveaxis(b, -1, 0))}
    out = linear_gmm(pd.DataFrame(a, columns=cols), loads, lags=4)
    d = b.mean(0)
    first = np.linalg.inv(d.T @ d) @ d.T @ a.mean(0)
    np.testing.assert_allclose(out.first_step, first)
    w = kernel(n, 4)

    def hac(params):
        g = a - b @ params
        s = g - g.mean(0)
        return s.T @ w @ s / n

    weight = np.linalg.inv(hac(first))
    influence = np.linalg.inv(d.T @ weight @ d) @ d.T @ weight
    theta = influence @ a.mean(0)
    error = a.mean(0) - d @ theta
    np.testing.assert_allclose(out.weight, weight)
    np.testing.assert_allclose(out.params, theta)
    np.testing.assert_allclose(out.covariance, influence @ hac(theta) @ influence.T / n)
    np.testing.assert_allclose(out.moments, a - b @ theta)
    assert out.j_test["statistic"] == pytest.approx(n * error @ weight @ error)
    assert out.j_test["df"] == 2 and out.j_test["p_value"] < .01


def test_gmm_identification_and_calendar_guards():
    rng = np.random.default_rng(71)
    a = pd.DataFrame(rng.normal(size=(70, 2)), columns=["A", "B"])
    x, y = a * 0 + [1, 0], a * 0 + [0, 1]
    a.iloc[50:] = np.nan
    fit = linear_gmm(a, {"x": x, "y": y}, as_of=49)
    assert fit.j_test is None
    np.testing.assert_allclose(fit.params, a.iloc[:50].mean())
    np.testing.assert_allclose(fit.covariance, a.iloc[:50].cov(ddof=0) / 50)
    for invalid in ({"x": x, "y": x}, {"x": x.iloc[1:]}, {"x": x[["B", "A"]]}, {}):
        with pytest.raises(ValueError):
            linear_gmm(a, invalid, as_of=49)
    with pytest.raises(ValueError, match="singular"):
        linear_gmm(a.assign(B=a.A), {"x": x}, as_of=49)
    with pytest.raises(ValueError, match="finite"):
        linear_gmm(a, {"x": x})
    with pytest.raises(ValueError, match="lags"):
        linear_gmm(a, {"x": x}, as_of=49, lags=50)


@pytest.fixture
def panel():
    rng = np.random.default_rng(800)
    dates = pd.bdate_range("2019", periods=360, tz="UTC")
    f = pd.DataFrame(rng.normal(0, .02, (360, 2)), dates, ["F", "G"])
    noise = rng.normal(0, .006, (360, 5))
    noise[:, 1] += noise[:, 0] * .8
    r = f.to_numpy() @ rng.normal(size=(2, 5)) + noise
    return pd.DataFrame(r, dates, list("ABCDE")), f


def test_spanning_joint_alpha_hac_accounts_for_cross_correlation(panel):
    r, f = panel
    r["B"] += .004
    fit = factor_spanning(r, f, lags=4)
    x = np.column_stack([np.ones(len(f)), f])
    projection = np.linalg.inv(x.T @ x) @ x.T
    coef = projection @ r.to_numpy()
    scores = (r.to_numpy() - x @ coef) * projection[0, :, None]
    cov = scores.T @ kernel(len(f), 4) @ scores * 360 / 357
    np.testing.assert_allclose(fit.covariance, cov)
    np.testing.assert_allclose(fit.alphas.coefficient, coef[0])
    np.testing.assert_allclose(fit.alphas.std_error, np.sqrt(np.diag(cov)))
    assert fit.joint_test["statistic"] == pytest.approx(coef[0] @ np.linalg.solve(cov, coef[0]))
    assert fit.joint_test["p_value"] < .001 and fit.joint_test["df"] == 5
    with pytest.raises(ValueError, match="singular"):
        factor_spanning(r.assign(B=r.A), f)
    with pytest.raises(ValueError, match="Exact"):
        factor_spanning(r.assign(A=f.F), f)


def test_centered_sdf_recovers_known_kernel_and_prices(panel):
    r, f = panel
    innovations = (f - f.mean()).to_numpy()
    slopes = [8., -4.]
    true_sdf = 1 - innovations @ slopes
    # Adjust only levels, preserving the sample covariances.
    r = r - r.mul(true_sdf, axis=0).mean()
    out = linear_sdf(r, f, lags=3)
    np.testing.assert_allclose(out.fit.params, slopes)
    np.testing.assert_allclose(out.risk_prices, np.cov(f.T, ddof=0) @ slopes)
    np.testing.assert_allclose(out.sdf, true_sdf)
    assert out.sdf.mean() == pytest.approx(1)
    np.testing.assert_allclose(out.pricing_errors, 0, atol=1e-15)
    # Accounting for estimated means changes the optimal weight, even at exact pricing.
    adjusted = r.to_numpy() * true_sdf[:, None] + np.outer(1 - true_sdf, r.mean())
    np.testing.assert_allclose(out.fit.moments, adjusted, atol=1e-15)
    long_run = adjusted.T @ kernel(len(f), 3) @ adjusted / len(f)
    np.testing.assert_allclose(out.fit.weight, np.linalg.inv(long_run))
    np.testing.assert_allclose(out.fit.params, linear_sdf(r, f + [.04, .02]).fit.params)


def test_sdf_frozen_euler_errors_and_cutoff(panel):
    r, f = panel
    train = r.iloc[:, :4]
    stop = f.index[259]
    fit = linear_sdf(train, f, as_of=stop)
    np.testing.assert_allclose(fit.pricing_errors, fit.fit.moments.mean(), atol=1e-14)
    future = f.iloc[260:] + [.02, -.01]
    actual = fit.evaluate(r[["E"]].iloc[260:], future)
    sdf = 1 - (future - f.iloc[:260].mean()) @ fit.fit.params
    np.testing.assert_allclose(actual.E, r.E.iloc[260:] * sdf)
    with pytest.raises(ValueError, match="subsequent"):
        fit.evaluate(r, f)
    with pytest.raises(ValueError, match="ordered factors"):
        fit.evaluate(r.iloc[260:], future[["G", "F"]])
    f.iloc[260:] = np.nan
    prefix = linear_sdf(train, f, as_of=stop)
    pd.testing.assert_series_equal(fit.fit.params, prefix.fit.params)
    with pytest.raises(ValueError, match="Underidentified"):
        linear_sdf(train, f.assign(G=f.F), as_of=stop)
