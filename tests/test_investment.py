from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from qfe_infra.economics import investment as firm
from qfe_infra.economics.julia_bridge import DEPOT, _encode, _invoke


@pytest.mark.parametrize("productivity", [.6, .8, 1.])
def test_unconstrained_reduction_and_penultimate_closed_form(productivity):
    p = firm.calibration()
    free = firm.reference(productivity=productivity, limit=None)
    slack = firm.reference(productivity=productivity, limit=2.)
    np.testing.assert_allclose(free, slack, rtol=0., atol=1e-6)
    np.testing.assert_allclose(free.investment, firm._unrestricted(p, .5, productivity), rtol=0., atol=1e-6)
    assert not free.shadow.any() and free.issuance.max() > .05
    beta, d, b = p["beta"], 1-p["depreciation"], p["curvature"]
    # Liquidation pays less than the current dollar cost of one extra unit.
    assert free.investment.iloc[-1] == pytest.approx(0., abs=1e-12)
    assert free.irreversibility.iloc[-1] == pytest.approx(1-beta*p["salvage"], abs=1e-10)
    k = free.capital.iloc[-2]
    exact = (beta*(productivity+beta*d*p["salvage"]-b*d*k)-1)/(p["adjustment"]+beta*b)
    assert free.investment.iloc[-2] == pytest.approx(exact, abs=1e-6)


def test_interior_formula_is_invalid_with_idle_capital():
    p = firm.calibration()
    with pytest.raises(ValueError, match="interior"):
        firm._unrestricted(p, 4., .6)
    path = firm.reference(capital=4., productivity=.6, limit=None)
    assert path.investment.iloc[0] < 1e-12 and path.irreversibility.iloc[0] > 0


def test_uniform_ceiling_change_is_discounted_sum_of_date_specific_multipliers():
    base, h = firm.reference(), 1e-5
    delta = (firm.reference(limit=.05+h).value[0]-firm.reference(limit=.05-h).value[0])/(2*h)
    weights = firm.calibration()["beta"]**np.arange(len(base))
    assert delta == pytest.approx(weights @ base.shadow, abs=1e-6)
    assert delta > base.shadow[0] > 0
    # Average q and marginal q differ with decreasing returns and funding constraints.
    assert base.value[0]/base.capital[0] > 2*base.marginal_q[0]


@pytest.mark.parametrize("invalid", [
    dict(capital=0.), dict(capital=4.1), dict(capital=True), dict(capital=np.nan),
    dict(productivity=.59), dict(productivity=np.inf), dict(productivity="1"),
    dict(limit=-.01), dict(limit=True), dict(limit=np.nan)])
def test_declared_domain(invalid):
    with pytest.raises(ValueError):
        firm.reference(**invalid)


@pytest.mark.parametrize("success", [False, True])
def test_rejects_failed_solver_or_falsely_claimed_optimum(monkeypatch, success):
    import scipy.optimize

    def fake(*args, **kwargs):
        return SimpleNamespace(success=success, x=np.zeros(8))

    monkeypatch.setattr(scipy.optimize, "minimize", fake)
    with pytest.raises(ValueError, match="optimization|dual"):
        firm.reference()


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    command = [sys.executable, "examples/investment.py", "--output-dir", str(tmp_path_factory.mktemp("ce9"))]
    path = Path(subprocess.check_output(command, text=True, timeout=120).strip())
    meta = json.loads(path.read_text())

    def table(name, keys):
        return pd.read_csv(path.with_name(f"{name}.csv"), float_precision="round_trip").set_index(keys)

    market = table("comparison", ["name"])
    info = table("convergence", ["name", "intervals"])
    paths = table("paths", ["name", "intervals", "year"])
    batch = []
    for row in meta["diagnostics"]:
        key = row["name"], row["intervals"]
        batch.append(dict(name=key[0], intervals=key[1], maxiter=row["maxiter"], grid_error=row["grid_error"],
                          path=paths.xs(key, level=("name", "intervals")).reset_index().values.tolist()))
    assert firm.verify(meta["parameters"], batch) == meta["diagnostics"]
    return meta, market, info, paths, batch


def test_verified_grid_convergence_and_output_versions(report):
    meta, comparison, info, paths, _ = report
    p = meta["parameters"]
    assert meta["schema"] == "ce.investment.v1" and meta["sample"] == "synthetic"
    assert meta["julia"] and meta["scipy"] and meta["source_sha256"]["investment.jl"]
    assert len(comparison) == 12 and len(info) == 60 and len(paths) == 480
    error = info.groupby(level="intervals").derivative_error.max()
    assert error.iloc[0] > .1 and (np.diff(error) < 0).all()
    assert error.iloc[-1] < p["derivative_tol"]
    finest = info.xs(p["intervals"][-1], level="intervals")
    assert finest.euler_error.max() < p["shadow_tol"] and finest.policy_error.max() < p["policy_tol"]
    assert info.reference_kkt.max() < p["reference_tol"]
    assert info.filter(like="identities.").max().max() < p["identity_tol"]


def test_funds_terminal_values_and_clipped_counterfactual(report):
    meta, comparison, _, paths, _ = report
    p = meta["parameters"]
    weight = p["beta"]**np.arange(p["years"])
    for (name, _), path in paths.groupby(level=["name", "intervals"]):
        np.testing.assert_allclose(path.operating+path.issuance, path.investment+path.adjustment+path.payout,
                                   rtol=0., atol=1e-12)
        assert not (path.payout*path.issuance).any()
        cash = path.payout-path.issuance
        terminal = p["salvage"]*path.next_capital.iloc[-1]
        pv = weight @ cash+p["beta"]**p["years"]*terminal
        assert path.value.iloc[0] == pytest.approx(pv, abs=1e-12)
        limit = comparison.loc[name, "limit"]
        if pd.notna(limit):
            assert path.issuance.max() <= limit
    levels = comparison.loc[["internal", "limited", "moderate", "unrestricted"]]
    assert levels.investment.is_monotonic_increasing and levels.value.is_monotonic_increasing
    assert levels.shadow.is_monotonic_decreasing and levels.binding_years.tolist() == [2, 2, 1, 0]
    assert comparison.loc["startup", "replanning_gain"] > .03
    assert comparison.loc["unrestricted", "value"] == pytest.approx(comparison.loc["slack", "value"], abs=1e-12)
    assert comparison.loc["mature", "shadow"] == 0 and comparison.loc["bootstrap", "total_issuance"] == 0


def test_corrupt_paths_funding_round_trips_and_false_duals_rejected(report):
    meta, _, _, _, batch = report
    p = meta["parameters"]
    m = p["intervals"][-1]
    case = next(c for c in p["cases"] if c["name"] == "limited")
    pristine = next(r for r in batch if r["name"] == "limited" and r["intervals"] == m)
    path = firm.reference()
    derivatives = firm._derivatives(p, case, path)

    def check(bad):
        with pytest.raises(ValueError):
            firm._check(p, case, m, bad, path, derivatives)

    for j in range(len(firm.COLUMNS)):
        bad = deepcopy(pristine)
        bad["path"][0][j] += .01
        check(bad)
    for change in (dict(intervals=0), dict(name="internal"), dict(grid_error=np.nan), dict(maxiter=0),
                   dict(path=pristine["path"][:-1])):
        check(dict(pristine, **change))
    # Simultaneous payout and issuance leave net flow unchanged but violate the financing policy.
    bad = deepcopy(pristine)
    bad["path"][-1][6] += .01
    bad["path"][-1][7] += .01
    check(bad)
    # Preserve the interpolated envelope identity while inflating a binding shadow price.
    bad = deepcopy(pristine)
    first = bad["path"][0]
    first[10] += .1
    first[9] += .1*(case["productivity"]-p["curvature"]*first[1]
                     +(1-p["depreciation"])*(1+p["adjustment"]*first[2]))
    with pytest.raises(ValueError, match="Finest"):
        firm._check(p, case, m, bad, path, derivatives)
    with pytest.raises(ValueError, match="Incomplete"):
        firm.verify(p, batch[:-1])


def test_actual_julia_iteration_exhaustion_rejected(report):
    parameters = dict(report[0]["parameters"], max_iter=1)
    raw = _encode(dict(schema="ce.investment.v1", units={}, parameters=parameters, request_id="failed"))
    with pytest.raises(RuntimeError, match="solve failed"):
        _invoke(raw, julia="julia", depot=DEPOT, timeout=90, script="investment.jl")
