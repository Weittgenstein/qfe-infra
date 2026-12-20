import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("linearmodels")

from qfe_infra.econometrics import ols


@pytest.fixture
def sample():
    rng = np.random.default_rng(103)
    x = pd.DataFrame(rng.normal(size=(400, 2)), columns=["x", "z"])
    y = 2 + x.x * 3 - x.z * 1.5 + rng.normal(size=len(x)) * (.2 + x.z.abs())
    return x, y


def reference(x, y):
    a = np.column_stack([np.ones(len(y)), x])
    inv = np.linalg.inv(a.T @ a)
    beta = inv @ a.T @ y.to_numpy()
    e = y.to_numpy() - a @ beta
    return a, inv, beta, e


def test_known_process_and_restrictions(sample):
    x, y = sample
    fit = ols(y, x)
    a, inv, beta, e = reference(x, y)
    np.testing.assert_allclose(fit.params, [2, 3, -1.5], atol=.2)
    np.testing.assert_allclose(fit.params, beta)
    np.testing.assert_allclose(fit.covariance, inv * (e @ e) / 397)
    np.testing.assert_allclose(fit.fitted + fit.residuals, y)
    assert fit.diagnostics["rank"] == 3
    assert 0 <= fit.diagnostics["breusch_pagan_p"] <= 1
    assert fit.table().loc["x", "lower"] > 0
    r = pd.DataFrame([[0, 1, 0]], columns=fit.params.index)
    assert fit.wald(r)["statistic"] == pytest.approx(fit.table().loc["x", "t"] ** 2)
    with pytest.raises(ValueError, match="singular"):
        fit.wald(pd.concat([r, r], ignore_index=True))


@pytest.mark.parametrize("kind", ["HC0", "HC1", "HC2", "HC3"])
def test_hc_matches_direct_sandwich(sample, kind):
    x, y = sample
    a, inv, _, e = reference(x, y)
    h = (a @ inv * a).sum(axis=1)
    adjust = {"HC0": 1, "HC1": 400 / 397, "HC2": 1 / (1 - h), "HC3": 1 / (1 - h)**2}
    expected = inv @ (a.T * (e**2 * adjust[kind])) @ a @ inv
    np.testing.assert_allclose(ols(y, x, cov=kind).covariance, expected, rtol=1e-10)


def test_overlapping_horizons(sample):
    x, y = sample
    y = y.rolling(5).sum().iloc[4:]
    x = x.loc[y.index]
    fit = ols(y, x, cov="hac", horizon=5)
    a, inv, _, e = reference(x, y)
    scores = a * e[:, None]
    meat = scores.T @ scores
    for lag in range(1, 5):
        c = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / 5) * (c + c.T)
    np.testing.assert_allclose(fit.covariance, inv @ meat @ inv * len(y) / fit.df_resid)
    assert fit.diagnostics["lags"] == 4
    for lag in [3, len(y), True]:
        with pytest.raises(ValueError):
            ols(y, x, cov="hac", horizon=5, lags=lag)
    with pytest.raises(ValueError, match="ordered"):
        ols(y[::-1], x[::-1], cov="hac")


def test_two_way_cluster_inclusion_exclusion(sample):
    x, y = sample
    dates, ids = np.divmod(np.arange(len(y)), 20)
    groups = pd.DataFrame(dict(date=dates, symbol=ids))
    a, inv, _, e = reference(x, y)
    scores = a * e[:, None]

    def cluster(g):
        sums = np.stack([scores[g == k].sum(axis=0) for k in np.unique(g)])
        n = len(sums)
        return inv @ sums.T @ sums @ inv * n / (n - 1) * 399 / 397

    expected = cluster(dates) + cluster(ids) - cluster(np.arange(len(y)))
    fit = ols(y, x, cov="cluster", clusters=groups)
    np.testing.assert_allclose(fit.covariance, expected)
    assert fit.inference_df == 19
    np.testing.assert_allclose(ols(y, x, cov="cluster", clusters=groups.date).covariance, cluster(dates))
    for invalid in (groups.iloc[::-1], groups * 0, groups.mask(groups == 0)):
        with pytest.raises(ValueError):
            ols(y, x, cov="cluster", clusters=invalid)


def test_input_guards(sample):
    x, y = sample
    for bad in (x.iloc[::-1], x.assign(copy=x.x), x.assign(y=np.inf),
                x.mask(x < 0), x.assign(unit=1), x.set_axis(["x", "x"], axis=1)):
        with pytest.raises(ValueError):
            ols(y, bad)
    with pytest.raises(ValueError, match="leverage"):
        ols(y, x.assign(one=(x.index == 0).astype(int)), cov="HC3")
    with pytest.raises(ValueError, match="Exact fit"):
        ols(x.x, x)
    with pytest.raises(ValueError):
        ols(y, x, cov="hac", clusters=x)
