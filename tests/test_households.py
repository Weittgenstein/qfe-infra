from copy import deepcopy
import json
import shutil

import numpy as np
import pytest

from qfe_infra.economics import households as h, structural
from qfe_infra.economics.julia_bridge import DEPOT


@pytest.fixture(scope="module")
def study():
    if not shutil.which("julia") or not (DEPOT / "packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    return h.household_study()


def test_mass_lottery_preserves_first_moment():
    a = np.array([0., 1., 4.])
    choices = np.array([[0., .5], [.2, .8], [2., 4.]])
    q = h._project(a, choices, [[.65, .35], [.2, .8]])
    assert np.allclose(q.toarray().sum(axis=1), 1)
    assert np.allclose(q @ a.repeat(2), choices.ravel())
    assert np.allclose(q.toarray()[1, :4], [.1, .4, .1, .4])


def test_piecewise_bellman_interior_and_discrete_choice():
    a = np.array([0., 1.])
    cash = np.array([[1.5]])
    ev = np.array([[0.], [1.]])
    assert h._bellman(a, cash, ev, True)[0, 0] == pytest.approx(.5)
    assert h._bellman(a, cash, ev, False)[0, 0] == pytest.approx(np.log(1.5))


def test_python_reference():
    p = h.calibration()
    saving, mass, gap = h._reference(p, p["grids"][0], 7.41786649)
    assert abs(gap) < .002 and np.allclose(mass.sum(axis=0), .5)
    assert saving.shape == mass.shape == (100, 2)
    assert mass[-1].sum() > .1


def test_clearing_and_grid_convergence(study):
    report, results = study
    json.dumps(report, allow_nan=False)
    assert results[0]["k"] == pytest.approx(7.4178, abs=.001)
    d = report["diagnostics"]
    coarse, fine = d["lab201_egm"], d["lab401_egm"]
    for field in ("method_rate_gap", "wealth_cdf_gap", "policy_gap_sup", "bellman_sup", "euler_sup"):
        assert fine[field] < coarse[field]
    assert fine["method_rate_gap"] < 1e-4 and fine["bellman_sup"] < 2e-5
    assert abs(fine["goods_gap"]) < 1e-8
    assert results[-1]["r"] == pytest.approx(.022027, abs=1e-6)
    assert d["lab201_vfi"]["capital_gap"] > .01


@pytest.mark.parametrize("column", range(5))
def test_corrupt_solver_row(study, column):
    r = deepcopy(study[1][-1])
    r["rows"][0][column] += 1
    p = h.calibration()
    with pytest.raises(ValueError):
        h._check(p, p["grids"][-1], r)


def test_reject_bad_envelope(monkeypatch):
    monkeypatch.setattr(structural, "_invoke", lambda *a, **k: b'{"status":"failed"}')
    with pytest.raises(ValueError, match="Mismatched"):
        h.household_study()


def test_structural_imports_without_demand_or_agent_packages():
    import subprocess
    import sys
    subprocess.run([sys.executable, "-c", """
import sys
for module in ("linearmodels", "statsmodels", "arch", "pyarrow", "llama_cpp", "pydantic", "scipy"):
    sys.modules[module] = None
from qfe_infra.economics import households, dsge
assert dsge.determinacy(dsge.calibration())["nk"]["determinate"]
assert len(households.calibration()["grids"]) == 3
"""], check=True)
