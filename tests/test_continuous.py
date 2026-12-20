from copy import deepcopy
import shutil

import numpy as np
import pytest

from qfe_infra.economics import continuous as ct
from qfe_infra.economics.julia_bridge import DEPOT


@pytest.fixture(scope="module")
def study():
    if not shutil.which("julia") or not (DEPOT / "packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    return ct.continuous_study()


def test_generator_reproduces_savings_and_conserves_mass():
    s = np.array([[0, .1], [-.1, .3], [-.2, 0.]])
    g = ct._generator(s, .5, .3)
    np.testing.assert_allclose(g @ np.repeat([0, .5, 1.], 2), s.ravel(), atol=1e-15)
    np.testing.assert_allclose(g @ np.ones(6), 0, atol=1e-15)
    np.testing.assert_allclose(g @ np.tile([0, 1.], 3), np.tile([.3, -.3], 3))
    s[-1, 1] = .1
    with pytest.raises(ValueError, match="boundary"):
        ct._generator(s, .5, .3)


def test_refinement_and_equilibrium(study):
    summary, _ = study
    assert "continuous.jl" in summary["source_sha256"]
    for a, b, c in (summary["diagnostics"][:3], summary["diagnostics"][3:]):
        assert c["lower_mass"] > .01 and c["upper_mass"] < 1e-4
        assert c["euler_mean"] < .005 and c["euler_mean"] < b["euler_mean"] < a["euler_mean"]
        assert abs(c["rate"]-b["rate"]) < .0006
        assert c["hjb"] < 1e-9 and c["stationary"] < 1e-10
        assert abs(c["goods_gap"]) < 1e-8 and abs(c["asset_gap"]) < 1e-8
        assert c["time"][-1]["l1"] < .07
        assert c["time"][-1]["l1"] < .4*c["time"][0]["l1"]
        assert max(t["mass_error"] for t in c["time"]) < 1e-12
    assert summary["diagnostics"][2]["capital"] == 0
    assert 6 < summary["diagnostics"][-1]["capital"] < 7


@pytest.mark.parametrize("column,reason", [(0,"keys"), (2,"constraint"), (3,"HJB"), (4,"stationary")])
def test_reject_corrupt_stationary_solution(study, column, reason):
    summary, rows = study
    corrupt = deepcopy(rows[0])
    corrupt["rows"][0][column] += .1
    with pytest.raises(ValueError, match=reason):
        ct._check(summary["parameters"], ct.calibration()["models"][0], 101, corrupt)


def test_check_every_transient_step_and_timing(study):
    summary, rows = study
    corrupt = deepcopy(rows[2])
    m = corrupt["paths"][1]["path"][0]
    m[0] -= .01
    m[1] += .01
    with pytest.raises(ValueError, match="transient"):
        ct._check(summary["parameters"], ct.calibration()["models"][0], 401, corrupt)


def test_missing_or_reordered_grid(study):
    summary, rows = study
    for bad in (rows[:-1], rows[::-1]):
        with pytest.raises(ValueError):
            ct.verify(summary["parameters"], bad)
