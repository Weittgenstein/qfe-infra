from dataclasses import replace
from math import exp, sqrt

import numpy as np
import pytest

from qfe_infra.stochastic import GBM, brownian_increments


P = GBM(spot=100, volatility=.2, measure="P", drift=.08)
Q = replace(P, drift=.05, measure="Q")
TIMES = [0, .12, .25, .5, 1]


def test_seed_replay_and_irregular_covariances():
    corr = np.array([[1, -.6, .2], [-.6, 1, .1], [.2, .1, 1]])
    dw = brownian_increments(TIMES, paths=80000, seed=1601, correlation=corr)
    prefix = brownian_increments(TIMES, paths=9, seed=1601, correlation=corr)
    np.testing.assert_array_equal(dw[:9], prefix)
    assert not np.array_equal(prefix, brownian_increments(TIMES, paths=9, seed=1602, correlation=corr))
    assert dw.shape == (80000, 4, 3)
    # Standardize each interval separately. Off-block covariances should vanish.
    z = (dw / np.sqrt(np.diff(TIMES))[None, :, None]).reshape(len(dw), -1)
    target = np.kron(np.eye(4), corr)
    np.testing.assert_allclose(z.mean(axis=0), 0, atol=5 / sqrt(len(z)))
    errors = np.cov(z.T) - target
    assert np.all(abs(errors) < 5 * np.sqrt((1 + target**2) / (len(z) - 1)))


@pytest.mark.parametrize("rho", [-1, 1])
def test_perfect_dependence(rho):
    dw = brownian_increments(TIMES, paths=10, seed=5, correlation=[[1, rho], [rho, 1]])
    np.testing.assert_allclose(dw[:, :, 0], rho * dw[:, :, 1], atol=1e-15)


def test_exact_gbm_transition_ito_term_and_refinement():
    dw = brownian_increments(TIMES, paths=500, seed=1602)[:, :, 0]
    prices = P.paths(TIMES, dw)
    assert prices.shape == (500, len(TIMES))
    np.testing.assert_array_equal(prices[:, 0], 100)
    np.testing.assert_allclose(np.diff(np.log(prices), axis=1), .06 * np.diff(TIMES) + .2 * dw, atol=2e-15)
    one_step = P.paths([0, 1], dw.sum(axis=1, keepdims=True))
    np.testing.assert_allclose(prices[:, -1], one_step[:, -1], rtol=1e-15)
    np.testing.assert_allclose(prices / Q.paths(TIMES, dw), np.tile(np.exp(.03*np.array(TIMES)), (500, 1)))


def test_physical_moments_and_conditional_discounted_martingale():
    dw = brownian_increments(TIMES, paths=120000, seed=1603)[:, :, 0]
    terminal = P.paths(TIMES, dw)[:, -1]
    m1, var = P.moments(1)
    assert m1 == pytest.approx(100 * exp(.08))
    assert m1**2 + var == pytest.approx(1e4 * exp(.20))
    assert abs(terminal.mean() - m1) < 5 * sqrt(var / len(terminal))
    squared = (terminal - m1)**2
    assert abs(squared.mean() - var) < 5 * squared.std(ddof=1) / sqrt(len(squared))
    discounted = Q.paths(TIMES, dw) * np.exp(-Q.rate * np.array(TIMES))
    # Nonconstant conditioning events depend only on the preceding observation.
    for i, diff in enumerate(np.diff(discounted, axis=1).T):
        for mask in [discounted[:, i] >= Q.spot, discounted[:, i] < Q.spot]:
            if mask.any():
                sample = diff[mask]
                assert abs(sample.mean()) < 5 * sample.std(ddof=1) / sqrt(len(sample))


def test_deterministic_limit_and_measure_guard():
    model = replace(P, volatility=0, drift=-.02)
    assert model.moments(0) == (100, 0)
    assert model.moments(1) == (100 * exp(-.02), 0)
    assert model.paths([0, 1], [[10]])[0, -1] == pytest.approx(100 * exp(-.02))
    with pytest.raises(ValueError, match="Q"):
        _ = P.rate


@pytest.mark.parametrize("corr", [[], [1], [[1, 0]], [[2]], [[True]], [[1, .4], [.5, 1]],
                                  [[np.nan]], [[1, 2], [2, 1]], [[1,.9,.9],[.9,1,-.9],[.9,-.9,1]]])
def test_reject_bad_correlations(corr):
    with pytest.raises(ValueError):
        brownian_increments(TIMES, paths=1, seed=1, correlation=corr)


@pytest.mark.parametrize("grid", [[], [0], [.1, 1], [0, 0], [0, 1, .5], [[0,1]], [0, np.inf], [0, 1j]])
def test_reject_bad_grid(grid):
    with pytest.raises(ValueError):
        brownian_increments(grid, paths=1, seed=1)


@pytest.mark.parametrize("args", [dict(seed=-1), dict(paths=0), dict(paths=1.0), dict(seed=True)])
def test_invalid_simulation(args):
    with pytest.raises(ValueError):
        brownian_increments(TIMES, **dict(dict(paths=1, seed=1), **args))


@pytest.mark.parametrize("args", [dict(spot=0), dict(spot=True), dict(drift=np.nan), dict(volatility=-1),
                                  dict(measure="physical")])
def test_bad_model(args):
    with pytest.raises(ValueError):
        replace(Q, **args)


def test_bad_path_input():
    for dw in ([], [1], [[1, 2]], [[np.nan]], [[[1]]]):
        with pytest.raises(ValueError):
            P.paths([0, 1], dw)
    with pytest.raises(ValueError):
        Q.moments(-1)
