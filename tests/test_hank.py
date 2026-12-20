from copy import deepcopy
import shutil

import numpy as np
import pytest

from qfe_infra.economics import hank
from qfe_infra.economics.julia_bridge import DEPOT


@pytest.fixture(scope="module")
def study():
    if not shutil.which("julia") or not (DEPOT / "packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    return hank.hank_study()


def test_log_household_bond_demand_derivative_without_risk():
    p = hank.calibration()
    p.update(income_risk=0., young=[.8], old=[.2], beta=[.95])
    # c + b = .7, c_old = .2 + Rb. Solve log optimum by hand.
    b = (.95*.7-.2/p["gross"])/1.95
    c = .7-b
    co = .2 + p["gross"]*b
    derivative = hank._local_derivatives(p, [[1, 1, b, 0, c, co, co, co, co]], 1, 1.)
    assert derivative[2, 5] == pytest.approx(.2/(1.95*p["gross"]**2))
    assert derivative[0, 2] == pytest.approx(-1/1.95)
    assert not derivative[3].any()


def test_constraints_sequence_space_and_perturbations(study):
    report, result = study
    assert "hank.jl" in report["source_sha256"]
    one, two = report["diagnostics"]
    assert [one["constrained_bonds"], two["constrained_bonds"]] == [1, 2]
    assert one["debt"] > two["debt"] > 0
    for stats, row in zip([one, two], result):
        assert max(stats["max_residuals"].values()) < 1e-10
        assert stats["jacobian_error"] < 1e-6
        assert max(stats["perturbation_errors"]) < 1e-7
        assert 3.99 < stats["halving_ratio"] < 4.01
        impact = stats["impact"]
        assert impact["consumption"] == pytest.approx(sum(impact[k] for k in hank.CHANNELS))
        assert impact["earnings"] < impact["direct_rate"] < impact["fiscal"] < 0
        assert impact["rate_feedback"] > 0
        assert np.count_nonzero(np.triu(row["jacobian"]["output"], 1)) > 0
    assert one["impact"]["repricing"] == one["impact"]["dividend"] == 0
    assert two["impact"]["repricing"] < 0 and two["impact"]["dividend"] < 0
    assert len(set(x[3] for x in result[1]["paths"][0]["agents"][:8])) > 2


@pytest.mark.parametrize("table,index,reason", [
    ("path", 1, "shock"), ("path", 3, "Price"), ("path", 6, "Government"),
    ("path", 8, "Goods"), ("agents", 1, "cohort"), ("agents", 4, "Household"),
    ("agents", 7, "Household")])
def test_corrupt_transitions(study, table, index, reason):
    report, result = study
    corrupt = deepcopy(result[1])
    corrupt["paths"][1][table][0][index] += .001
    with pytest.raises(ValueError, match=reason):
        hank._check_economy(report["parameters"], 2, corrupt)


def test_channel_errors_cannot_cancel(study):
    report, result = study
    corrupt = deepcopy(result[1])
    jac = corrupt["jacobian"]
    jac["earnings"][4][7] += .01
    jac["fiscal"][4][7] -= .01
    with pytest.raises(ValueError, match="channel"):
        hank._check_economy(report["parameters"], 2, corrupt)


def test_feasible_but_suboptimal_portfolio(study):
    report, result = study
    corrupt = deepcopy(result[0])
    row = corrupt["paths"][0]["agents"][0]
    row[2] += .01
    row[4] -= .01
    for j in range(5, 9):
        row[j] += .0101
    with pytest.raises(ValueError, match="KKT"):
        hank._check_economy(report["parameters"], 1, corrupt)


def test_incomplete_hank_result(study):
    report, result = study
    with pytest.raises(ValueError):
        hank.verify(report["parameters"], result[:1])
