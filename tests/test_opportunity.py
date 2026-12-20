import numpy as np
import pytest

from qfe_infra.control import Market, Preferences, merton, solve_opportunity


MARKET = Market(.02, [.08], [[.04]])


def solve(loading=.12, corr=-.6, psi=None, nodes=161, **kwargs):
    return solve_opportunity(MARKET, Preferences(2., .04, .04, psi), horizon=2., loading=loading,
                             reversion=.7, volatility=.8, correlation=corr, nodes=nodes, **kwargs)


@pytest.mark.parametrize("psi", [None, .5, .8, 1.4])
def test_constant_limit_at_every_horizon(psi):
    path = solve(0, psi=psi)
    p = Preferences(2., .04, .04, psi)
    refs = [merton(MARKET, p, remaining=t, wealth=1.) for t in path.remaining]
    np.testing.assert_allclose(path.weights, .75, atol=1e-9)
    np.testing.assert_allclose(path.propensity[:, 80], [r.consumption for r in refs], rtol=2e-7)
    np.testing.assert_allclose(np.exp(p.q*path.log_equivalent[:, 80])/p.q,
                               [r.value for r in refs], rtol=2e-7)


def test_demand_decomposition_and_first_order_condition():
    path = solve()
    assert np.max(abs(path.hedging[0])) == 0
    assert np.max(abs(path.hedging[:, [0,-1]])) == 0
    assert np.max(abs(solve(corr=0.).hedging)) == 0
    assert np.ptp(path.myopic) > 1 and path.hedging[-1, 80] > 0
    # Differentiate the value rather than its logarithm.
    value = -np.exp(-path.log_equivalent[-1])
    cross = np.gradient(value, path.states)/value
    return_premium = .06 + .2*.12*path.states
    expected = (return_premium + .2*.8*(-.6)*cross)/(.04*2)
    np.testing.assert_allclose(path.weights[-1, 1:-1], expected[1:-1], atol=2e-5)


def test_spatial_refinement_and_additive_restriction():
    a, b, c = (solve(nodes=n) for n in (81, 161, 321))
    error = lambda u, v: np.max(abs(u.hedging[-1]-v.hedging[-1, ::2]))
    assert error(b, c) < .5 * error(a, b)
    np.testing.assert_allclose(b.weights, solve(psi=.5).weights)


@pytest.mark.parametrize("kwargs", [dict(nodes=5), dict(corr=2), dict(steps=0), dict(loading=np.inf)])
def test_invalid_opportunities(kwargs):
    with pytest.raises(ValueError):
        solve(**kwargs)
