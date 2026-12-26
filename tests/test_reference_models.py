"""Phase 35 and CE18. Local snapshots and first-release temporal boundaries."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import qfe_infra.economics.reference as ref
from qfe_infra.economics.julia_bridge import DEPOT, _encode


def test_released_source_identities_are_still_accepted():
    # Measured from the public 0.3.0 wheel. Even changing a reporting import
    # can invalidate a stored study. Review the equations before migrating pins.
    released = {
        "hank": "70e44107121eb46c14f694ee59c509427480221d5ccc2802945dffdb3bae5f25",
        "aiyagari": "3a03c571b97a1602b6d3b2dc9e6c78143d0bed00f21a5fbcd95ec9d4b3ffccad",
        "rbc": "fdae95e7f8ee4e4c8d310ee82f09d9896ce0d663745d7c441667083fd288c051",
    }
    for name, pin in released.items():
        assert pin in (ref._digest(ref._sources(name)), ref._PREVIOUS[name])


def need_julia():
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")


def test_catalog_and_calibration_are_independent_and_lightweight():
    assert ref.catalog()["hank"]["frequency"] == "model period"
    p = ref.calibrate("hank")
    p["phi_pi"] = 1.8
    assert ref.calibrate("hank")["phi_pi"] == 1.5
    with pytest.raises(ValueError, match="available_at"):
        ref.solve("hank", p)
    with pytest.raises(ValueError, match="Unknown"):
        ref.calibrate("unknown")
    subprocess.run([sys.executable, "-c", """
import sys
for module in ("linearmodels", "statsmodels", "scipy", "pyarrow", "torch"):
    sys.modules[module] = None
from qfe_infra.economics import reference
assert len(reference.calibrate("hank")["beta"]) == 8
assert len(reference.catalog()) == 3
"""], check=True)


@pytest.mark.parametrize("key,bad", [
    ("assets", [True]), ("young", [0.] * 8), ("beta", [.9]), ("income_risk", 1),
    ("periods", 1), ("kkt_tol", 10), ("gross", 0.), ("phi_pi", False), ("shock", float("nan")),
])
def test_invalid_parameters_before_solver(key, bad):
    with pytest.raises(ValueError):
        ref.solve("hank", dict(ref.calibrate("hank"), **{key: bad}),
                  available_at="2024-01-01T00:00Z", julia="absent")


def test_weighted_normal_income_by_age_and_imputation():
    frame = pd.DataFrame([
        dict(Y1=h*10+i, YY1=h, WGT=10 if h == 1 and i == 1 else 1,
             AGE=34 if h < 3 else 67, NORMINC=100*h)
        for i in range(1, 6) for h in range(1, 5)])
    p, stats = ref._income_grid(frame, 3)
    np.testing.assert_allclose(np.mean([p["young"], p["old"]], axis=1), [.7, .3])
    # First implicate has p90 = 100, the rest 200. Pooled weights would give 200.
    assert stats["young"]["p90_over_p10"] == pytest.approx(1.8)
    assert stats["old"]["p90_over_p10"] == pytest.approx(4/3)
    assert p["young"][2]/p["young"][0] == pytest.approx(1.8)
    with pytest.raises(ValueError, match="Missing"):
        ref._income_grid(frame.iloc[1:].query("Y1 != 21"), 3)
    with pytest.raises(ValueError, match="unavailable"):
        ref.survey_hank(None, source=dict(ingested_at="2025-01-01T00:00Z"), as_of="2024-01-01T00:00Z")


@pytest.fixture(scope="module")
def hank():
    need_julia()
    return ref.solve("hank")


def test_hank_restore_and_parameter_invalidation(hank, tmp_path):
    path = tmp_path/"model.json"
    digest = hank.save(path)
    before = ref.load(path, as_of="2024-01-01T00:00Z", digest=digest, parameters=ref.calibrate("hank"))
    assert hank == before
    with pytest.raises(FileExistsError):
        hank.save(path)
    edited = dict(before.parameters, phi_pi=1.7)
    with pytest.raises(ValueError, match="Stale"):
        ref.load(path, as_of=None, parameters=edited)
    with pytest.raises(ValueError, match="Incompatible"):
        ref.load(path, as_of=None, name="rbc")
    with pytest.raises(ValueError, match="digest"):
        ref.load(path, as_of=None, digest="other")
    edited = deepcopy(before)
    edited.solution[-1]["price"] += .05
    with pytest.raises(ValueError, match="digest"):
        edited.save(tmp_path/"other.json")
    with pytest.raises(ValueError, match="digest"):
        ref.household_response(edited, [0.]*12)


@pytest.mark.parametrize("fault,pattern", [("version", "Incompatible"), ("jacobian", "curve"),
                                             ("source", "revision"), ("date", "time")])
def test_recomputed_internal_checksum_does_not_bypass_verification(hank, tmp_path, fault, pattern):
    path = tmp_path/"snapshot.json"
    hank.save(path)
    record = json.loads(path.read_bytes())
    del record["digest"]
    if fault == "version":
        record["card"]["version"] = 2
    if fault == "source":
        record["card"]["sources"]["hank.jl"] = "stale"
    if fault == "jacobian":
        record["solution"][-1]["jacobian"]["inflation"][0][0] += .5
    if fault == "date":
        record["card"]["method"] = "custom calibration"
    path.write_bytes(_encode(dict(record, digest=sha256(_encode(record)).hexdigest())))
    with pytest.raises(ValueError, match=pattern):
        ref.load(path, as_of=None)


def test_hank_income_mpc_and_non_linear_impact(hank):
    p = hank.parameters
    shock = p["shock"]*p["persistence"]**np.arange(p["periods"])
    values = ref.household_response(hank, shock)
    assert values["mpc"][0] == pytest.approx(1)
    assert min(values["mpc"]) < .52
    assert np.mean(values["equity"]) == pytest.approx(1)
    assert np.mean(values["bonds"]) == pytest.approx(hank.solution[-1]["debt"])
    plus, minus = [np.array(r["agents"])[:8, 4] for r in hank.solution[-1]["paths"][1:3]]
    np.testing.assert_allclose(values["change"], (plus-minus)/2, rtol=0, atol=1e-10)
    with pytest.raises(ValueError):
        ref.household_response(hank, shock[:-1])


def test_aiyagari_restore_policy_and_wealth(tmp_path):
    need_julia()
    pytest.importorskip("scipy")
    model = ref.solve("aiyagari")
    model.save(tmp_path/"ay.json")
    saved = ref.load(tmp_path/"ay.json", as_of=None, digest=model.digest)
    law = np.array(saved.solution[-1]["rows"])[:, -1].reshape(-1, 2)
    assets = saved.parameters["grids"][-1]["assets"]
    assert law.sum() == pytest.approx(1)
    assert assets @ law.sum(axis=1) == pytest.approx(saved.solution[-1]["k"], abs=1e-6)
    assert saved.diagnostics["lab401_egm"]["stationarity_l1"] < 2e-12


@pytest.fixture(scope="module")
def fit():
    need_julia()
    pytest.importorskip("linearmodels")
    pytest.importorskip("arch")
    from qfe_infra.economics import empirical_validation as ce14, reference_gdp as gdp
    rows, _ = ce14.synthetic_archive()
    solution = ref.solve("rbc")
    estimate = gdp.estimate(solution, rows, as_of=rows[30].known, available_at=rows[30].known+pd.Timedelta(1,"h"))
    return solution, rows, estimate


def test_posterior_freeze_availability_and_reestimation(fit, tmp_path):
    from qfe_infra.economics import reference_gdp as gdp
    from qfe_infra.integration import observe

    solution, rows, model = fit
    path = tmp_path/"posterior.json"
    model.save(path)
    with pytest.raises(ValueError, match="unavailable"):
        ref.load(path, as_of=rows[30].known)
    issued = model.card["available_at"]
    saved = ref.load(path, as_of=issued)
    assert saved.diagnostics["identification"]["dense_error"] < 1e-8
    assert saved.card["through"] == "2018Q2"
    variables = gdp.parameters(saved, as_of=issued)
    assert not observe(variables, as_of=rows[30].known).versions
    assert len(observe(variables, as_of=issued).versions) == 2
    assert variables[0].source == model.digest
    with pytest.raises(ValueError, match="before"):
        gdp.estimate(solution, rows, as_of=rows[32].known, available_at=issued)
    updated = gdp.estimate(saved, rows, as_of=rows[32].known)
    assert model.digest == saved.digest != updated.digest
    assert updated.card["through"] == "2018Q3"
    options = dict(name="rbc", method=model.card["method"])
    assert ref.select([updated, saved], as_of=issued, **options) == saved
    assert ref.select([saved, updated], as_of=rows[32].known, **options) == updated
    with pytest.raises(ValueError, match="eligible"):
        ref.select([saved], as_of=rows[30].known, **options)


def test_restored_gdp_forecasts_remain_frozen_under_revisions_and_future_data(fit):
    from qfe_infra.economics import reference_gdp as gdp

    solution, rows, model = fit
    cutoff = rows[32].known
    with pytest.raises(ValueError, match="fitted"):
        gdp.forecast(solution, rows, as_of=cutoff)
    initial = gdp.forecast(model, rows, as_of=model.card["available_at"])
    updated = gdp.forecast(model, rows, as_of=cutoff)
    assert initial["model_sha256"] == updated["model_sha256"]
    assert initial["filtered"] != updated["filtered"]
    assert updated["p05"] < updated["mean"] < updated["p95"]
    assert updated["target"] == "2018Q4"
    altered = list(rows)
    altered[1] = replace(rows[1], value=99.)
    altered[34] = replace(rows[34], value=-41.)
    assert gdp.forecast(model, altered[::-1], as_of=cutoff) == updated
    assert gdp.forecast(model, altered, as_of=rows[34].known)["mean"] != updated["mean"]
    altered[0] = replace(rows[0], value=20.)
    with pytest.raises(ValueError, match="prefix"):
        gdp.forecast(model, altered, as_of=cutoff)
    with pytest.raises(ValueError, match="unavailable"):
        gdp.forecast(model, rows, as_of=rows[30].known)
    draw = gdp.simulate(model, as_of=cutoff, periods=20, seed=5)
    assert draw == gdp.simulate(model, as_of=cutoff, periods=20, seed=5)
    assert min(draw["growth"]) > -100


def test_restored_gdp_equals_direct_ce6_prediction(fit):
    from qfe_infra.economics import reference_gdp as gdp
    from qfe_infra.economics.estimation import RBC, fit_prefixes

    solution, rows, model = fit
    y = 100*np.log1p(np.array([r.value for r in rows[:32:2]])/100)
    independent = next(fit_prefixes(RBC, gdp._systems(solution), y, [16]))
    for prior, dist in independent.items():
        replay = gdp.forecast(model, rows, as_of=model.card["available_at"], prior=prior)
        assert abs(replay["mean"] - dist.gdp_forecast()) < 1e-10
        assert abs(replay["p05"] - 100*np.expm1(dist.quantile(.05)/100)) < 1e-10
