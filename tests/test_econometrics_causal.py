import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from qfe_infra.econometrics import difference_in_differences, iv_2sls, local_projections, ols


def iv_data():
    z, x, u, e = np.random.default_rng(44).normal(size=(4, 1200))
    d = 1.3 * z + x + u
    return pd.DataFrame(dict(y=1 + 2 * d + x + u + e, d=d, z=z, x=x))


@pytest.mark.parametrize("cov", ["classical", "HC1", "cluster"])
def test_iv_structural_residuals_and_first_stage(cov):
    data = iv_data()
    ids = pd.Series(data.index % 50) if cov == "cluster" else None
    result = iv_2sls(data.y, data[["d"]], data[["z"]], controls=data[["x"]], cov=cov, clusters=ids)
    reg = result.regression
    assert reg.params.d == pytest.approx(2, abs=.1)
    assert ols(data.y, data[["d", "x"]]).params.d > 2.2
    stage = result.first_stage.loc["d"]
    assert stage.partial_r_squared > .5
    assert stage.distribution.startswith("F" if cov == "classical" else "chi2")
    z = np.column_stack([np.ones(len(data)), data.x, data.z])
    x = np.column_stack([np.ones(len(data)), data.x, data.d])
    beta = np.linalg.solve(z.T @ x, z.T @ data.y)
    np.testing.assert_allclose(reg.params, beta)
    residual = data.y - x @ beta
    np.testing.assert_allclose(reg.residuals, residual, atol=1e-12)
    if cov == "HC1":
        inv = np.linalg.inv(z.T @ x)
        meat = z.T @ ((residual.to_numpy()**2)[:, None] * z)
        expected = inv @ meat @ inv.T * len(x) / (len(x) - 3)
        np.testing.assert_allclose(reg.covariance, expected)


def test_iv_guards():
    d = iv_data()
    for bad in (d[["z"]].iloc[::-1], d[["d"]], d[[]], d[["z"]].assign(dup=d.z)):
        with pytest.raises(ValueError):
            iv_2sls(d.y, d[["d"]], bad)
    with pytest.raises(ValueError, match="Underidentified"):
        iv_2sls(pd.Series([1., 3, 2, 4]), pd.DataFrame({"d": [-1, -1, 1, 1]}),
                pd.DataFrame({"z": [-1, 1, -1, 1]}))


def event_data():
    days = pd.bdate_range("2023", periods=7, tz="UTC")
    ids = [f"ID{i}" for i in range(40)]
    index = pd.MultiIndex.from_product([days, ids], names=["datetime", "symbol"])
    t, i = np.divmod(np.arange(len(index)), len(ids))
    outcome = 10 + np.cos(t) + i / 10 + 2 * ((i < 20) & (t >= 3))
    outcome += np.random.default_rng(54).normal(scale=.1, size=len(i))
    return pd.Series(outcome, index=index), ids[:20], days


def test_did_matches_change_in_group_means_and_event_path():
    y, treated, days = event_data()
    fit = difference_in_differences(y, treated, days[3])
    means = y.groupby([y.index.get_level_values(1).isin(treated),
                       y.index.get_level_values(0) >= days[3]]).mean()
    assert fit.params.treatment == pytest.approx(means[True, True] - means[True, False]
                                                - means[False, True] + means[False, False])
    path = difference_in_differences(y, treated, days[3], dynamic=True, as_of=days[5])
    assert "event_-1" not in path.params and "event_3" not in path.params
    np.testing.assert_allclose(path.params, [0, 0, 2, 2, 2], atol=.12)
    assert path.inference_df == 39


def test_did_requires_post_and_explicit_sample():
    y, treated, days = event_data()
    for outcome, group, day in [(y, treated, days[0]), (y.iloc[1:], treated, days[3]),
                                (y, ["absent"], days[3])]:
        with pytest.raises(ValueError):
            difference_in_differences(outcome, group, day)


def test_local_projections_recover_response_without_future_outcomes():
    rng = np.random.default_rng(402)
    shock = pd.Series(rng.normal(size=1600))
    y = 2 * shock + .6 * shock.shift(1, fill_value=0) + rng.normal(size=len(shock))
    path = local_projections(y, shock, max_horizon=3, as_of=1499)
    np.testing.assert_allclose(path.coefficient, [2, .6, 0, 0], atol=.16)
    assert path.hac_lags.tolist() == [0, 1, 2, 3]
    assert path.last_origin.tolist() == [1499, 1498, 1497, 1496]
    y.iloc[1500:] = 1e6
    pd.testing.assert_frame_equal(path, local_projections(y, shock, max_horizon=3, as_of=1499))
    with pytest.raises(ValueError):
        local_projections(y, shock, max_horizon=3, bandwidth=1)
