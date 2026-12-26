"""Reproduce the design, not just the headline coefficient."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from qfe_infra.claims import iv_record, research_record, save_record, target_check, verify_report
from qfe_infra.integration import Information, Observation, Quantity, observe


DATE = "2024-01-01T00:00Z"
CUTOFF = "2024-04-01T00:00Z"
RATE = Quantity("bp", "quarter", "rate", "economy", "nominal", "scenario")
INPUT = Observation("US", "rate", RATE, 24.85, DATE, DATE, DATE, "path-1", "estimated", "equilibrium")


def experiment():
    response = target_check(INPUT.read(RATE), target=25, tolerance=.01, unit=RATE.unit, horizon="impact")
    residuals = np.array([.001, .621, -.01])
    diagnostic = target_check(np.max(np.abs(residuals)), target=0, tolerance=.02, unit="bp", horizon="3 quarters")
    return research_record(Information(CUTOFF, (INPUT,)), question="Did the rate reach its target?",
                           entrypoint="my_project.policy", specification={"persistence": .6},
                           facts=dict(response=response, max_error=diagnostic),
                           pending=["Review identification"])


def test_saved_incomplete_work_and_replay(tmp_path):
    record = experiment()
    assert record["status"] == "partial"
    assert not record["facts"]["response"]["met"]
    assert not record["facts"]["max_error"]["met"]
    path = tmp_path / "draft.json"
    pin = save_record(path, record)
    assert sha256(path.read_bytes()).hexdigest() == pin
    with pytest.raises(FileExistsError):
        save_record(path, {"other": 1})
    saved = json.loads(path.read_text())
    verify_report(saved, experiment(), pin=pin)
    with pytest.raises(ValueError, match="digest"):
        verify_report(saved, experiment(), pin="0"*64)


def test_inputs_distinguish_assumptions_from_observations_with_the_same_units():
    inputs = Information(CUTOFF, (INPUT, replace(INPUT, entity="A", role="observable", method=""),
                                  replace(INPUT, entity="B", role="assumed", method="scenario")))
    record = research_record(inputs, question="Which rates are observed?", entrypoint="custom",
                             specification={"unit": "bp"}, facts={"sources": 1})
    assert record["inputs"]["provenance"] == [
        dict(name="rate", role=role, method=method, rows=1)
        for role, method in [("assumed", "scenario"), ("estimated", "equilibrium"), ("observable", "")]]
    relabelled = deepcopy(record)
    relabelled["inputs"]["provenance"][0]["role"] = "observable"
    with pytest.raises(ValueError, match="inputs"):
        verify_report(relabelled, record)


def test_claim_boundaries():
    for change in (
        lambda x: x["facts"]["response"].update(actual=25., met=True),
        lambda x: x["facts"]["max_error"].update(actual=.019, unit="percent"),
        lambda x: x.update(status="computed", pending=[]),
        lambda x: x.update(scope="Identified causal effect"),
        lambda x: x["facts"].update(exclusion_test="passed"),
        lambda x: x["inputs"].update(as_of=DATE),
    ):
        report = experiment()
        change(report)
        with pytest.raises(ValueError, match="Mismatched"):
            verify_report(report, experiment())


@pytest.mark.parametrize("x,tol", [(np.nan, 1), (0, -1), (True, .5), (1, np.inf)])
def test_invalid_experiment(x, tol):
    with pytest.raises(ValueError):
        target_check(x, target=0, unit="bp", tolerance=tol, horizon="impact")


@pytest.fixture
def panel():
    pytest.importorskip("arch")
    pytest.importorskip("linearmodels")
    rng = np.random.default_rng(78)
    periods = pd.date_range("2017-03-31", periods=24, freq=pd.offsets.QuarterEnd(), tz="UTC")
    spec = Quantity("log", "quarter", "index", "firms", "real")
    rows = []
    for e in range(12):
        for t in periods:
            z, x, u, v = rng.normal(size=4)
            p = z + x + u
            y = -.8*p + .4*x + u + v + e
            for k, value in zip(("price", "demand", "cost", "income"), (p, y, z, x)):
                rows.append(Observation(str(e), k, spec, value, t, t, t, "baseline"))
    return rows


def demand(rows, **kwargs):
    return iv_record(observe(rows, as_of=CUTOFF), question="Price sensitivity?",
                     outcome="demand", endogenous=["price"], instruments=["cost"],
                     controls=["income"], effects=["entity", "period"],
                     clusters=["entity", "period"], assumptions=["Cost excluded from demand"], **kwargs)


def test_iv_actual_joint_sample_and_design(panel):
    record = demand(panel)
    facts = record["facts"]
    assert record["status"] == "computed"
    assert len(facts["rows"]) == 12*24 == facts["diagnostics"]["nobs"]
    assert facts["diagnostics"]["cluster_counts"] == [12, 24]
    assert record["specification"]["effects"] == ["entity", "period"]
    assert facts["first_stage"]["price"]["partial_r_squared"] > 0
    assert "const" in record["specification"]["design"]
    # Balanced-panel Frisch-Waugh-Lovell. Remove both effects without the
    # dummy matrix, then partial out income and solve the scalar IV moment.
    a = np.array([row.value for row in panel]).reshape(12, 24, 4)
    within = a - a.mean(0) - a.mean(1, keepdims=True) + a.mean((0, 1))
    p, y, z, x = within.reshape(-1, 4).T
    z = z - x*(x @ z)/(x @ x)
    assert facts["coefficients"]["price"] == pytest.approx((z @ y)/(z @ p), abs=1e-10)
    for group in ["clusters", "effects", "controls"]:
        altered = deepcopy(record)
        altered["specification"][group].pop()
        with pytest.raises(ValueError, match="specification"):
            verify_report(altered, record)
    shortened = demand(panel, start="2022-01-01T00:00Z")
    assert len(shortened["facts"]["rows"]) == 12*4
    with pytest.raises(ValueError, match="facts"):
        verify_report(shortened, record)


def test_iv_release_delay_withdrawal_and_missing_cells(panel):
    original = panel[0]
    correction = replace(original, value=3, source="correction", published_at=DATE)
    late = replace(correction, available_at="2024-05-01T00:00Z")
    expected = demand(panel)
    verify_report(demand([late, *reversed(panel)]), expected)
    with pytest.raises(ValueError, match="Future"):
        Information(CUTOFF, (late,))
    with pytest.raises(ValueError, match="inputs"):
        verify_report(demand([correction, *panel]), expected)
    with pytest.raises(ValueError, match="Unavailable"):
        demand([*panel, replace(correction, value=None)])
    with pytest.raises(ValueError, match="Missing"):
        demand(panel[1:])
