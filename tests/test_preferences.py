from math import exp

import pytest

from qfe_infra.control import Preferences


@pytest.mark.parametrize("gamma", [.5, 2., 3.])
def test_recursive_equals_independent_discounted_tree(gamma):
    q = 1 - gamma
    rho = .04
    additive = Preferences(gamma, rho, 2)
    recursive = Preferences(gamma, rho, 2, 1/gamma)
    leaves = [additive.terminal(w) for w in [3, 7]]
    expected = (1-exp(-rho*.2)) / rho * 4**q/q
    expected += (exp(-rho*.2)-exp(-rho)) / rho * (.3 * 5**q + .7 * 6**q)/q
    expected += exp(-rho) * (.3 * 6**q + .7 * 14**q)/q
    for pref in (additive, recursive):
        child = [pref.step(c, .8, [v], [1]) for c, v in zip([5, 6], leaves)]
        assert pref.step(4, .2, child, [.3, .7]) == pytest.approx(expected, rel=1e-13)
        assert pref.aggregator(4, leaves[0]) == pytest.approx((4**q/q-rho*leaves[0], -rho))


@pytest.mark.parametrize("gamma,psi", [(2., 1.5), (.6, .8), (2., .8)])
def test_certainty_equivalent_and_continuous_limit(gamma, psi):
    pref = Preferences(gamma, .05, 1, psi)
    p, q = pref.p, pref.q
    v = pref.step(3, .5, [pref.terminal(1), pref.terminal(4)], [.5, .5])
    ce = ((1 + 4**q)/2)**(1/q)
    d = exp(-.025)
    assert (q*v)**(1/q) == pytest.approx(((1-d)*3**p/.05 + d*ce**p)**(1/p))
    h = 1e-6
    f, derivative = pref.aggregator(3, v)
    assert (pref.step(3, h, [v], [1]) - v)/h == pytest.approx(f, rel=3e-6)
    assert (pref.aggregator(3, v+h)[0]-pref.aggregator(3, v-h)[0])/(2*h) == pytest.approx(derivative)


@pytest.mark.parametrize("params", [(1,.04,1), (2,.04,1,1), (0,.04,1), (2,0,1),
                                    (2,.04,-1), (2,.04,1,float("nan"))])
def test_unsupported_preferences(params):
    with pytest.raises(ValueError):
        Preferences(*params)


@pytest.mark.parametrize("args", [(1,1,[1],[1]), (1,1,[-1],[.9]), (1,1,[-1,-2],[2,-1]),
                                  (0,1,[-1],[1]), (1,0,[-1],[1])])
def test_preference_domain(args):
    with pytest.raises(ValueError):
        Preferences(2, .04, 1, .7).step(*args)
