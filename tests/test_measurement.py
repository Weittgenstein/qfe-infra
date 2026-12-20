from dataclasses import replace
import shutil

import numpy as np
import pytest

pytest.importorskip("statsmodels")

from qfe_infra.economics import measurement
from qfe_infra.economics.julia_bridge import DEPOT


@pytest.fixture(scope="module")
def batch():
    if not shutil.which("julia") or not (DEPOT / "packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    return measurement.rbc_systems([0., .5, .7, .96])


def test_consumption_policy_and_identification(batch):
    report, systems = batch
    assert report["diagnostics"]["policy_sup"] < 1e-11
    assert report["diagnostics"]["lyapunov_sup"] < 1e-11
    assert report["diagnostics"]["min_moment_slope"] > .49
    for system in systems:
        x = system.selection
        assert system.design @ x == 400
        F = system.transition
        assert F[0, 0] == pytest.approx(.96206148)
        assert F[2] @ x == 1


@pytest.mark.parametrize("index", range(4))
def test_dense_gaussian_filter_and_prefix(batch, index):
    model = batch[1][index]
    y = model.simulate(32, .006, 606)
    assert max(measurement.check_filter(model, y, .006).values()) < 1e-10
    assert y.shape == (32,)
    prefix = model.filter(y[:12], .006)
    y[12:] += 1000
    result = model.filter(y, .006)
    np.testing.assert_array_equal(result.filtered_state[:, :12], prefix.filtered_state)
    np.testing.assert_array_equal(result.predicted_state[:, :13], prefix.predicted_state)
    np.testing.assert_array_equal(result.llf_obs[:12], prefix.llf_obs)


def test_scalar_gaussian_update_by_hand():
    model = measurement.System(np.array([[.5]]), np.ones(1), np.array([[4/3]]), np.ones(1), 2., 1., .5)
    result = model.filter([3], 1.)
    assert result.llf == pytest.approx(-.5*(np.log(2*np.pi*7/3)+3/7))
    assert result.filtered_state[0, 0] == pytest.approx(4/7)
    assert result.predicted_state[0, 1] == pytest.approx(2/7)
    assert result.filtered_state_cov[0, 0, 0] == pytest.approx(4/7)
    with pytest.raises(ValueError):
        replace(model, noise_sd=0).filter([2], 1.)


@pytest.mark.parametrize("grid", [[0.], [.1, .1], [.1, .05], [.5, 1.], [0., np.nan], [-1., .1]])
def test_bad_grid_fails_without_julia(grid):
    with pytest.raises(ValueError, match="grid"):
        measurement.rbc_systems(grid, julia="unavailable")


@pytest.mark.parametrize("y, sd", [([], 1), ([np.inf], 1), ([0, np.nan], 1),
                                    ([[0]], 1), ([2], 0.), ([2], -1.)])
def test_reject_incomplete_samples(batch, y, sd):
    with pytest.raises(ValueError):
        batch[1][0].filter(y, sd)


@pytest.mark.parametrize("field", ["rho", "iterations", "residual", "transition", "stationary", "design",
                                   "missing", "duplicate"])
def test_reject_corrupt_solution(batch, field):
    p = batch[0]["parameters"]
    rows = [dict(rho=r, iterations=335, residual=0., transition=s.transition.tolist(),
                 stationary=s.stationary.tolist(), design=s.design.tolist())
            for r, s in zip(p["rhos"], batch[1])]
    if field in ("transition", "stationary"):
        rows[-1][field][0][2] += .01
    elif field == "design":
        rows[-1][field][-1] *= -1
    elif field == "missing":
        rows.pop()
    elif field == "duplicate":
        rows.append(rows[-1])
    else:
        rows[-1][field] = -1
    with pytest.raises(ValueError):
        measurement._verify(p, rows)
