import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from qfe_infra.control import solve_costs, solve_income


def solve(**options):
    params = dict(safe_gross=1., wealth=100., income=[10., 10.], income_risk=.6,
                  correlation=.5, liability=30., gamma=2., floor=5.)
    return solve_income([.8, 1.3], **{**params, **options})


def test_correlation_and_nonanticipating_budgets():
    positions = []
    for rho in (-1., -.6, 0., .6, 1.):
        s = solve(correlation=rho)
        positions.append(s.weights[0][0])
        assert [len(x) for x in s.weights] == [1, 4]
        mass = s.probabilities.reshape(4, 4).sum(axis=1)
        assert mass @ [1, -1, -1, 1] == pytest.approx(rho)
        assert mass.sum() == pytest.approx(1)
        for i, w in enumerate(s.weights):
            outcome = s.wealth[i][:, None]*(1+np.outer(w, [-.2,-.2,.3,.3])) + [4.,16.,4.,16.]
            np.testing.assert_allclose(s.wealth[i+1], outcome.ravel())
        assert s.projected_gradient < 1e-6
    assert (np.diff(positions) < 0).all()


def test_zero_income_zero_liability_recovers_terminal_crra():
    ref = solve_costs([.8, 1.3], [.5,.5], safe_gross=1., gamma=2., periods=3, cost=0.)
    s = solve(income=[0., 0., 0.], liability=0., correlation=0.)
    for x in s.weights:
        np.testing.assert_allclose(x, ref.bands[-1].lower, atol=1e-5)
    assert s.mean_shortfall == s.shortfall_probability == 0


def test_funding_risk_and_tangent_extension():
    s = solve(income=[10.], liability=111., correlation=0.)
    def loss(x):
        net = 100*(1+x*np.array([-.2,-.2,.3,.3])) + np.array([4.,16.,4.,16.])-111
        return np.mean([1/v if v >= 5 else 1/5+(5-v)/25 for v in net])
    opt = minimize_scalar(loss, bounds=(0, 1), method="bounded", options={"xatol": 1e-10})
    assert s.weights[0][0] == pytest.approx(opt.x, abs=2e-6)
    assert 0 < s.shortfall_probability < 1
    assert s.shortfall_probability == np.mean(s.surplus < 0)
    assert s.mean_shortfall == pytest.approx(np.maximum(-s.surplus, 0).mean())


def test_no_investment_and_deterministic_liability():
    s = solve(max_weight=0., income=[0.,0.], liability=130.)
    assert s.mean_shortfall == pytest.approx(30.)
    assert s.shortfall_probability == 1.


@pytest.mark.parametrize("params", [dict(correlation=1.1), dict(income=[]), dict(floor=0.),
                                    dict(income_risk=2), dict(liability=-1), dict(max_weight=1.1)])
def test_invalid_cash_flows(params):
    with pytest.raises(ValueError):
        solve(**params)
