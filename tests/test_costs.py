import numpy as np
import pytest
from scipy.optimize import brentq

from qfe_infra.control import Limits, solve_costs


def solve(cost=.01, **kwargs):
    return solve_costs([.8, 1.3], [.5, .5], safe_gross=1., gamma=2., periods=4,
                       cost=cost, **kwargs)


def test_band_and_cash_identity():
    solution = solve()
    for band in solution.bands:
        assert 0 < band.lower < band.upper < 1
        for x in [0., band.lower, (band.lower+band.upper)/2, band.upper, 1.1]:
            result = band.execute(100, x)
            assert result.cash == pytest.approx(100*(1-x)-result.trade-result.fee)
            assert (100*x+result.trade)/(100-result.fee) == pytest.approx(result.weight)
            assert result.fee == pytest.approx(abs(result.trade)*.01)
            if band.lower <= x <= band.upper:
                assert result.trade == result.fee == 0


def test_zero_cost_matches_discrete_euler_and_small_cost_limit():
    optimum = brentq(lambda w: -.2/(1-.2*w)**2+.3/(1+.3*w)**2, 0, 1)
    for k, tol in [(0, 2e-7), (1e-6, 2e-5)]:
        for b in solve(k).bands:
            assert b.lower == pytest.approx(optimum, abs=tol)
            assert b.upper == pytest.approx(optimum, abs=tol)
    for k in [0, .001]:
        for b in solve(k, limits=Limits(max_gross=.15)).bands:
            assert b.lower == b.upper == .15


def test_exhaustive_two_period_bellman():
    sol = solve(nodes=201)
    grid = sol.grid
    # Exhaust all post-trade weights, including the option of inactivity.
    portfolio = 1 + grid[:, None]*np.array([-.2, .3])
    def value(x, continuation):
        fraction = grid-x
        fee = .01*abs(fraction)/(1+.01*np.sign(fraction)*grid)
        return np.max((1-fee)*continuation)
    one = 1/np.mean(1/portfolio, axis=1)
    after = grid[:, None]*np.array([.8,1.3])/portfolio
    stay = 1/np.mean(1/(1+after[..., None]*np.array([-.2,.3])), axis=2)
    future = np.maximum(stay, [[value(x,one) for x in row] for row in after])
    two = 1/np.mean(1/(portfolio*future), axis=1)
    np.testing.assert_allclose(sol.equivalents[1], [value(x,two) for x in grid], atol=3e-6)


def test_financing_caps_and_forced_sale():
    for borrow, expected in [(True, 1.2), (False, 1.)]:
        sol = solve_costs([.95, 1.3], [.4,.6], safe_gross=1, periods=3, gamma=2,
                          cost=.01, limits=Limits(2, borrow=borrow), borrowing_limit=.2)
        b = sol.bands[-1]
        assert b.upper == b.lower == expected
        assert b.execute(100., 1.3).trade < 0


@pytest.mark.parametrize("kwargs", [dict(cost=-.1), dict(nodes=0), dict(limits=Limits(2,short=True)),
                                    dict(limits=Limits(6,borrow=True),borrowing_limit=5.)])
def test_reject_unsupported_or_insolvent(kwargs):
    with pytest.raises(ValueError):
        solve(**kwargs)
