from math import exp

import numpy as np
import pytest

from qfe_infra.control import Market, Preferences, merton, solve_hjb


MARKET = Market(.02, [.10, .07], [[.04, .01], [.01, .09]])


def solve(psi, nodes=81, steps=64, **kwargs):
    return solve_hjb(MARKET, Preferences(2, .04, .04, psi), horizon=2,
                     wealth_bounds=(exp(-1), exp(1)), nodes=nodes, steps=steps, **kwargs)


def test_boundaries_terminal_and_additive_restriction():
    a, b = solve(None), solve(.5)
    for name in ("values", "consumption", "weights"):
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), rtol=1e-10)
    np.testing.assert_allclose(a.values[0], -25 / a.wealth)
    for i, j in [(0, 1), (-1, -2)]:
        np.testing.assert_allclose(a.values[:, i]*a.wealth[i], a.values[:, j]*a.wealth[j])
    # Rebuild the last implicit step in wealth coordinates via the chain rule.
    h = np.log(a.wealth[1] / a.wealth[0])
    v = a.values[-1]
    vx = (v[2:] - v[:-2]) / (2*h)
    vxx = np.diff(v, n=2)/h**2
    pi = a.weights[-1]
    var = ((pi @ MARKET.covariance)*pi).sum(axis=1)
    c = a.consumption[-1]
    rhs = vx*(.02 + pi @ [.08, .05] - c/a.wealth[1:-1]) + .5*var*(vxx-vx) - 1/c - .04*v[1:-1]
    np.testing.assert_allclose(rhs, (v - a.values[-2])[1:-1]*32, atol=1e-9)


@pytest.mark.parametrize("psi", [None, .75])
def test_space_and_time_refinement(psi):
    ref = merton(MARKET, Preferences(2, .04, .04, psi), remaining=2, wealth=1)

    def errors(n, t):
        grid = solve(psi, n, t)
        assert grid.residuals.max() < 1e-9
        return [np.max(abs(grid.values[-1]*grid.wealth/ref.value-1)),
                np.max(abs(grid.consumption[-1]/grid.wealth[1:-1]/ref.consumption-1)),
                np.max(abs(grid.weights[-1]-ref.weights))]

    space = np.array([errors(n, 256) for n in (41, 81, 161)])
    time = np.array([errors(161, t) for t in (32, 64, 128)])
    assert (np.diff(space, axis=0) < 0).all()
    assert space[-1, 2] < space[0, 2]/15
    assert (time[1:, :2] < .56 * time[:-1, :2]).all()
    assert (space[-1] < [.006, .002, 7e-6]).all()


def test_invalid_mesh_and_failure_to_converge():
    with pytest.raises(ValueError, match="Nonmonotone"):
        solve(.75, nodes=7)
    with pytest.raises(ValueError, match="grid"):
        solve(None, steps=0)
    with pytest.raises(ArithmeticError, match="budget"):
        solve(.75, steps=16, max_iterations=1)
