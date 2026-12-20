import numpy as np
import pandas as pd
import pytest

pytest.importorskip("linearmodels")

from qfe_infra.econometrics import factor_regression, ols, panel_regression
from qfe_infra.ml import Dataset


def panel():
    rng = np.random.default_rng(431)
    days = pd.bdate_range("2020", periods=40, tz="UTC")
    keys = pd.MultiIndex.from_product([days, list("ABCDEF")], names=["datetime", "symbol"])
    keys = keys.delete([0, 3, 22, 45])
    x = pd.DataFrame(rng.normal(size=(len(keys), 2)), keys, ["a", "b"])
    effect = np.sin(keys.codes[0]) + keys.codes[1]
    y = effect + 1.5 * x.a - x.b + rng.normal(size=len(keys)) * .2
    return x, y


@pytest.mark.parametrize("effects", ["entity", "time", "both", "pooled"])
def test_unbalanced_against_dummy_ols(effects):
    x, y = panel()
    fit = panel_regression(y, x, effects=effects, cov="classical")
    dummies = x.index.to_frame(index=False)
    for name, effect in (("datetime", "time"), ("symbol", "entity")):
        if effects in (effect, "both"):
            for i in dummies[name].unique()[1:]:
                x[f"{name}_{i}"] = dummies[name].eq(i).to_numpy(dtype=float)
    ref = ols(y, x)
    assert fit.df_resid == ref.df_resid
    np.testing.assert_allclose(fit.residuals, ref.residuals, atol=1e-11)
    np.testing.assert_allclose(fit.covariance.loc[["a", "b"], ["a", "b"]],
                               ref.covariance.loc[["a", "b"], ["a", "b"]], atol=1e-11)
    if effects == "both":
        np.testing.assert_allclose(fit.params, [1.5, -1], atol=.05)


def test_two_way_covariance_and_random_intercept():
    x, y = panel()
    groups = x.index.to_frame()
    ref = ols(y, x, cov="cluster", clusters=groups)
    fit = panel_regression(y, x, effects="pooled")
    np.testing.assert_allclose(fit.covariance, ref.covariance, atol=1e-11)
    assert fit.inference_df == 5
    re = panel_regression(y, x, effects="random", cov="entity")
    np.testing.assert_allclose(re.params[["a", "b"]], [1.5, -1], atol=.2)
    np.testing.assert_allclose(re.residuals + re.fitted, y)


def test_overlap_kernel_by_session_not_observation():
    x, y = panel()
    fit = panel_regression(y, x, effects="pooled", cov="kernel", horizon=5)
    a = x.copy()
    a.insert(0, "const", 1.)
    inv = np.linalg.inv(a.T @ a)
    scores = a.mul(fit.residuals, axis=0).groupby(level=0).sum().to_numpy()
    meat = scores.T @ scores
    for h in range(1, 5):
        c = scores[h:].T @ scores[:-h]
        meat += (1 - h / 5) * (c + c.T)
    np.testing.assert_allclose(fit.covariance, inv @ meat @ inv * len(x) / fit.df_resid, atol=1e-10)
    with pytest.raises(ValueError):
        panel_regression(y, x, cov="time", horizon=5)


def test_absorbed_wrong_axis_and_disconnected():
    x, y = panel()
    with pytest.raises(ValueError, match="absorbed"):
        panel_regression(y, x.assign(entity=x.index.codes[1]))
    with pytest.raises(ValueError, match="UTC"):
        panel_regression(y[::-1], x[::-1])
    keep = (x.index.codes[0] < 20) == (x.index.codes[1] < 3)
    with pytest.raises(ValueError, match="Disconnected"):
        panel_regression(y[keep], x[keep])


def test_mature_training_only_and_session_gap():
    x, y = panel()
    days = x.index.get_level_values(0).unique()
    split = pd.Series("train", index=days)
    split.iloc[20:25] = "purged"
    split.iloc[25:] = "validation"
    data = Dataset(x, y.to_frame(3), split, days.to_series().shift(-4).to_frame(3), pd.DataFrame())
    fit = factor_regression(data, as_of=days[17], horizon=3)
    assert fit.diagnostics["last_signal"] == days[13].isoformat()
    assert fit.diagnostics["last_maturity"] == days[17].isoformat()
    data.y.loc[days[14]:] = 1e6
    assert fit.params.equals(factor_regression(data, as_of=days[17], horizon=3).params)
    later = factor_regression(data, as_of=days[-1], horizon=3)
    assert later.diagnostics["last_signal"] == days[19].isoformat()
    data.X = data.X.drop(days[7], level=0)
    data.y = data.y.loc[data.X.index]
    with pytest.raises(ValueError, match="compress"):
        factor_regression(data, as_of=days[-1], horizon=3)
