from dataclasses import replace
from math import exp

import numpy as np
import pytest

from qfe_infra.derivatives import EuropeanOption, black_scholes, finite_difference
from qfe_infra.stochastic import GBM, diffusion_generator


Q = GBM(spot=100, volatility=.2, measure="Q", drift=.05)
CALL = EuropeanOption(kind="call", strike=100, maturity=1)
PUT = replace(CALL, kind="put")


def test_generator_on_nonuniform_grid_matches_ito_polynomials():
    x = np.array([-1., -.5, -.1, .05, .3, 1.])
    b = -.1 * x[1:-1]
    a = .4 + x[1:-1]**2
    op = diffusion_generator(x, drift=b, diffusion=a)
    assert np.all(op.diagonal < 0)
    np.testing.assert_array_equal(op.apply(np.ones_like(x)), 0)
    np.testing.assert_allclose(op.apply(x), b, atol=1e-14)
    np.testing.assert_allclose(op.apply(x**2), 2*x[1:-1]*b + a**2, atol=1e-14)
    with pytest.raises(ValueError):
        op.apply(x[1:-1])


@pytest.mark.parametrize("nodes,b,a", [([0,1], 0, 1), ([0,1,1], 0, 1), ([1,0,2], 1, 1),
                                        ([0,1,2], 1, .2), ([0,1,2], 0, -1),
                                        ([0,1,2], [1,2], 1), ([0,1,2], 0, np.nan)])
def test_reject_invalid_spatial_operator(nodes, b, a):
    with pytest.raises(ValueError):
        diffusion_generator(nodes, drift=b, diffusion=a)


@pytest.mark.parametrize("option", [CALL, PUT])
def test_banded_solver_against_dense_system_with_boundary_rows(option):
    # Construct each generator row by matching moments of 1, y and y².
    grid = np.exp(np.linspace(-1, 1, 13))
    operator = np.zeros((13, 13))
    for i in range(1, 12):
        local = grid[i-1:i+2]
        operator[i, i-1:i+2] = np.linalg.solve(
            np.vstack([np.ones(3), local, local**2]), [0, 0, (.2*grid[i])**2])
    values = option.payoff(grid * option.strike)
    eye = np.eye(len(grid))
    for i in range(9):  # four half steps, five full steps
        rhs = values if i < 4 else (eye + operator / 14) @ values
        values = np.linalg.solve(eye - operator / 14, rhs)
    reference = exp(-.05) * np.interp(exp(.05), grid, values)
    result = finite_difference(Q, option, space_steps=12, time_steps=7, log_width=1)
    assert result == pytest.approx(reference, abs=1e-12)


@pytest.mark.parametrize("option", [CALL, PUT])
def test_separate_space_time_and_domain_refinement(option):
    def price(n, t=256, width=2):
        return finite_difference(Q, option, space_steps=n, time_steps=t, log_width=width)

    exact = black_scholes(Q, option)
    spatial = [abs(price(n) - exact) for n in (80, 160, 320, 640)]
    assert spatial[-1] < .001 and all(3.8 < a/b < 4.2 for a, b in zip(spatial, spatial[1:]))
    # Compare at fixed spatial resolution to remove the spatial error floor.
    fine_time = price(640, 1024)
    temporal = [abs(price(640, t) - fine_time) for t in (8, 16, 32, 64)]
    assert temporal[-1] < .0002 and all(3.8 < a/b < 4.2 for a, b in zip(temporal, temporal[1:]))
    assert abs(price(640) - price(960, width=3)) < 1e-10


@pytest.mark.parametrize("spot,rate,vol,time", [(91,-.04,.15,1), (123,.03,.4,2),
                                               (100,0,.2,.001), (105,.15,.09,.25)])
def test_off_grid_bounds_and_parity(spot, rate, vol, time):
    q = replace(Q, spot=spot, drift=rate, volatility=vol)
    calls = [replace(option, maturity=time) for option in (CALL, PUT)]
    c, p = [finite_difference(q, option, space_steps=800) for option in calls]
    pv = 100*exp(-rate*time)
    assert c - p == pytest.approx(spot - pv, abs=1e-10)
    assert max(spot-pv, 0) - 1e-10 <= c <= spot
    assert max(pv-spot, 0) - 1e-10 <= p <= pv
    for option, value in zip(calls, (c, p)):
        assert abs(value - black_scholes(q, option)) < .005


@pytest.mark.parametrize("overrides", [dict(space_steps=3), dict(space_steps=5), dict(time_steps=1),
                                       dict(time_steps=True), dict(log_width=.01), dict(log_width=np.inf)])
def test_bad_grid_or_forward_outside_domain(overrides):
    with pytest.raises(ValueError):
        finite_difference(Q, CALL, **overrides)


def test_expiry_zero_volatility_and_measure_boundary():
    for q, option in [(replace(Q, volatility=0), CALL), (Q, replace(PUT, maturity=0))]:
        assert finite_difference(q, option) == black_scholes(q, option)
        with pytest.raises(ValueError, match="Q"):
            finite_difference(replace(q, measure="P"), option)
