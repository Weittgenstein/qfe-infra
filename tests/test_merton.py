import numpy as np
import pytest
from scipy.integrate import quad

from qfe_infra.control import Market, Preferences, merton


SINGLE = Market(.02, [.10], [[.04]])
MULTI = Market(.02, [.10, .07], [[.04, .01], [.01, .09]])


@pytest.mark.parametrize("gamma", [.6, 2., 4.])
def test_one_asset_and_additive_consumption(gamma):
    pref = Preferences(gamma, .04, 3.)
    ref = merton(SINGLE, pref, remaining=7, wealth=13)
    assert ref.weights[0] == pytest.approx(.08 / (.04 * gamma))
    decay = (.04 - (1-gamma)*(.02 + .08**2/(2*gamma*.04))) / gamma
    annuity, _ = quad(lambda t: np.exp(-decay*t), 0, 7)
    b = annuity + 3**((1-gamma)/gamma) * np.exp(-decay*7)
    assert ref.consumption == pytest.approx(13/b)
    assert ref.value == pytest.approx(13**(1-gamma)*b**gamma/(1-gamma))
    assert ref.target(1/12).withdrawal == pytest.approx(13/(12*b))


@pytest.mark.parametrize("psi", [None, .5, .7, 1.3])
def test_multivariate_first_order_conditions_and_hjb(psi):
    pref = Preferences(2., .04, 3., psi)
    w, tau = 7., 2.

    def solve(t, wealth):
        return merton(MULTI, pref, remaining=t, wealth=wealth)

    ref = solve(tau, w)
    assert solve(0., w).value == pytest.approx(pref.terminal(w))
    assert solve(0., w).consumption == pytest.approx(w * 3**(1-pref.elasticity))
    pi = np.array(ref.weights)
    excess = np.array([.08, .05])
    np.testing.assert_allclose(np.asarray(MULTI.covariance) @ pi * pref.gamma, excess)
    h = 1e-4
    v, c = ref.value, ref.consumption
    vw = (solve(tau, w+h).value - solve(tau, w-h).value)/(2*h)
    vt = (solve(tau+h, w).value - solve(tau-h, w).value)/(2*h)
    f = lambda x: pref.aggregator(x, v)[0]
    assert (f(c+h) - f(c-h))/(2*h) == pytest.approx(vw, rel=1e-8)
    drift = (.02 + excess @ pi) * w - c
    variance = pi @ MULTI.covariance @ pi * w**2
    assert vt == pytest.approx(f(c) + vw*drift - .5*pref.gamma*vw/w*variance, rel=1e-8)
    assert solve(tau, 2*w).consumption == pytest.approx(2*c)


def test_zero_growth_and_no_risk_premium():
    res = merton(Market(.08, [.08], [[1.]]), Preferences(2., .04, 2., 2.), remaining=3, wealth=10)
    assert res.weights == (0.,)
    assert res.consumption == 2.


@pytest.mark.parametrize("time,wealth", [(-1, 1), (2, 0), (np.inf, 1)])
def test_invalid_state(time, wealth):
    with pytest.raises(ValueError):
        merton(SINGLE, Preferences(2., .04, 1.), remaining=time, wealth=wealth)
