from copy import deepcopy
import shutil

import numpy as np
import pytest

from qfe_infra.economics import dsge
from qfe_infra.economics.julia_bridge import DEPOT


@pytest.fixture(scope="module")
def study():
    if not shutil.which("julia") or not (DEPOT / "packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    return dsge.dsge_study()


def test_rbc_resource_and_euler():
    p = dsge.calibration()
    steady = dsge._rbc(p)[0]
    k, y = steady["capital"], steady["output"]
    assert k == pytest.approx(28.348419)
    assert y == pytest.approx(steady["consumption"]+p["delta"]*k)
    assert p["beta"]*(1-p["delta"]+p["alpha"]*y/k) == pytest.approx(1)
    assert dsge.determinacy(p)["rbc"]["determinate"]


@pytest.mark.parametrize("phi,determinate", [(.5, False), (1., False), (1.5, True)])
def test_taylor_principle_with_no_output_response(phi, determinate):
    p = dict(dsge.calibration(), phi_y=0, phi_pi=phi)
    assert dsge.determinacy(p)["nk"]["determinate"] is determinate
    if not determinate:
        with pytest.raises(ValueError, match="Indeterminate"):
            dsge._verify(p, {})


@pytest.mark.parametrize("name", ["nk", "rbc"])
def test_zero_shock_steady_state(name):
    p = dsge.calibration()
    shock = np.zeros(20)
    x = dsge._linear(p, name, shock)
    assert not x.any() and dsge._nonlinear(p, name, shock, x) < 1e-12


def test_perturbations(study):
    report, result = study
    for d in report["diagnostics"].values():
        assert d["determinate"]
        assert 3.95 < d["ratio"] < 4.05
        assert d["equations_sup"] < 1e-10
    for path in result["paths"]:
        t, shock, x, y, z, rate = path["rows"][0]
        if path["name"] == "rbc":
            assert x == 0 and y == pytest.approx(shock) and z > 0
        else:
            assert x < 0 and y < 0 and z < 0 and rate > 0


@pytest.mark.parametrize("case", ["shock", "time", "rule", "linear", "missing", "duplicate", "steady"])
def test_refuse_corruption(study, case):
    data = deepcopy(study[1])
    paths = data["paths"]
    if case == "missing":
        paths.pop()
    elif case == "duplicate":
        paths[-1] = paths[0]
    elif case == "steady":
        data["steady"]["output"] += 1
    else:
        i, j = {"shock": (1, 1), "time": (2, 0), "rule": (5, 5), "linear": (0, 3)}[case]
        paths[i]["rows"][1][j] += .01
    with pytest.raises(ValueError):
        dsge._verify(dsge.calibration(), data)
