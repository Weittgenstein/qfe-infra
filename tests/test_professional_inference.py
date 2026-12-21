import numpy as np
import pandas as pd
import pytest

pytest.importorskip("linearmodels")
pytest.importorskip("arch")

from qfe_infra.econometrics.estimation import (
    ar_test, cohort_effects, indirect, likelihood, moments, posterior, simulated, stability,
)


def test_normal_location_and_delta():
    y = np.arange(20.)/10
    mle = likelihood(lambda t: -.5*(y-t[0])**2, [0.])
    np.testing.assert_allclose(mle.params, [y.mean()], atol=1e-7)
    np.testing.assert_allclose(mle.covariance, [[1/20]])
    _, cov = mle.delta(lambda p: p**2, lambda p: [2*p])
    assert cov[0, 0] == pytest.approx(4*y.mean()**2/20)


def test_overidentified_and_clustered_against_closed_form():
    rng = np.random.default_rng(43)
    y = rng.normal(size=(200, 2))+3
    fit = moments(lambda t: y-t[0], [1.], efficient=True)
    w = np.linalg.inv(np.cov(y.T, bias=True))
    assert fit.params[0] == pytest.approx(w.sum(0) @ y.mean(0)/w.sum())
    assert fit.covariance[0, 0] == pytest.approx(1/(w.sum()*len(y)))
    assert 0 <= fit.diagnostics["j_pvalue"] <= 1
    groups = np.arange(200)//4
    g = moments(lambda t: y[:, :1]-t[0], [0.], clusters=groups)
    assert g.covariance[0, 0] == pytest.approx(np.var(y[:, 0].reshape(-1, 4).mean(1))/50)
    h = moments(lambda t: y[:, :1]-t[0], [0.], lags=1)
    v = y[:, 0]-y[:, 0].mean()
    assert h.covariance[0, 0] == pytest.approx((v@v+v[:-1]@v[1:])/len(v)**2)


def test_weak_or_boundary_withholds_wald_and_overidentification():
    y = np.arange(20).reshape(10, 2)
    for fn, bounds in [(lambda p: y-p[0]-p[1], (-np.inf, np.inf)),
                       (lambda p: y-p, (-1., 1.))]:
        result = moments(fn, [0., 0.], bounds=bounds)
        assert result.covariance is None
        with pytest.raises(ValueError, match="unavailable"):
            result.delta(lambda x: x, lambda x: np.eye(2))
    with pytest.raises(ValueError, match="positive"):
        moments(lambda p: y-p, [0., 0.], weight=np.ones((2, 2)))


def test_monte_carlo_uncertainty_and_auxiliary_match():
    z = np.arange(20.)/10
    def simulate(p, n, rng):
        return p[0]+rng.normal(size=n)
    fit = simulated(z, simulate, lambda x: x[:, None], [0.], draws=30, seed=44)
    indirect_fit = indirect(z, simulate, lambda x: [x.mean()], [0.], covariance=[[.05]], draws=30, seed=44)
    offsets = np.array([np.random.default_rng(s).normal(size=20).mean()
                        for s in np.random.SeedSequence(44).spawn(30)])
    assert fit.params[0] == pytest.approx(z.mean()-offsets.mean())
    assert indirect_fit.params[0] == pytest.approx(fit.params[0])
    assert indirect_fit.covariance[0, 0] == pytest.approx(.05+offsets.var(ddof=1)/30)


def test_bayes_normalization_and_stability():
    fit = posterior([[2.], [4.]], [-1001., -1001.], np.log([.25, .75]))
    assert fit.params[0] == pytest.approx(3.5)
    assert fit.covariance[0, 0] == pytest.approx(.75)
    assert stability(np.repeat([-1., 1.], 30), regressors=1)["pvalue"] < .001
    with pytest.raises(ValueError):
        posterior([[1], [1]], [0, 1], [1, 1])


def test_anderson_rubin_null_even_without_a_first_stage():
    rng = np.random.default_rng(41)
    instrument = rng.normal(size=100)
    exposure = np.ones(100)
    y = 10*instrument+rng.normal(size=100)
    result = ar_test(y, exposure, instrument[:, None], null=2, robust=False)
    r = np.corrcoef(y, instrument)[0, 1]
    assert result["statistic"] == pytest.approx(98*r*r/(1-r*r))
    assert result["pvalue"] < .001


def test_unbalanced_adoption_and_unavailable_controls():
    adoption = pd.Series([1, 1, 2, 2, 3, 3, 3])
    panel = pd.DataFrame(np.add.outer(np.arange(4.), np.arange(7.)))
    for t in range(4):
        panel.loc[t] += adoption.where(adoption <= t, 0.)*5
    panel.loc[1, 6] = np.nan
    fit = cohort_effects(panel, adoption, as_of=3)
    assert fit.att.tolist() == [5., 5., 10.]
    assert fit.controls.tolist() == [4, 3, 2]
    assert cohort_effects(panel, adoption, as_of=1).att.tolist() == [5.]


@pytest.mark.parametrize("mean, start, interior", [
    (-.1, .5, False), (0., .5, False), (1., 0., True), (1., 2., True), (2.1, 0., False)])
def test_constrained_location_and_active_start(mean, start, interior):
    y = np.arange(-2., 3.)+mean
    g = moments(lambda p: y[:, None]-p[0], [start], bounds=(0., 2.))
    a = indirect(y, lambda p, n, rng: np.full(n, p[0]), lambda y: [y.mean()],
                 [start], bounds=(0., 2.), covariance=[[.1]], draws=3)
    for result in (g, a):
        assert result.params[0] == pytest.approx(np.clip(mean, 0., 2.), abs=1e-6)
        assert result.diagnostics["regular"] is interior
        assert result.diagnostics["boundary"] is not interior
        assert (result.covariance is not None) is interior


@pytest.mark.parametrize("scale", [1e-6, .01, 1., 1e6])
def test_common_scale_preserves_solution_and_reports_original_criterion(scale):
    y = np.arange(-2., 3.)[:, None]
    def estimate(mean):
        return moments(lambda p: scale*(mean+y-p[0]), [.5], bounds=(0., 2.))
    assert estimate(0.).covariance is None
    interior = estimate(.01)
    assert interior.params[0] == pytest.approx(.01, abs=1e-9)
    assert interior.covariance[0, 0] == pytest.approx(.4)
    assert estimate(-.25).diagnostics["criterion"]/scale**2 == pytest.approx(5*.25**2)
