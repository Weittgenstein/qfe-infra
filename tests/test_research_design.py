from dataclasses import replace

import pytest

from examples.study_design import proposals
from qfe_infra.research_design import Design, review


def test_survey_plan_and_unsupported_policy():
    local, model, stop = proposals()
    assert local["status"] == "reviewable" and local["method_facts"] is None
    assert model["status"] == "blocked" and model["missing"] == ["asset mapping", "income transition"]
    assert model["method_facts"]["id"] == "distributional_hank"
    assert stop["status"] == "abstain"


def test_escalation_needs_evidence_and_compatible_inputs():
    design = Design("Issuer elasticity", "Log demand on price", "Exclusion conditional on controls",
                    "Demand and costs move together", "Pretrend", "No valid instrument",
                    "Simultaneity", ("supply shifter",), ("Exogeneity",))
    common = dict(method="panel_iv", route="catalog", period="model period",
                  required=["demand"], available=["demand"], escalate=True)
    report = review(design, **common)
    assert {"unjustified_escalation", "missing_inputs", "missing_grant", "period_mismatch"} <= set(report["issues"])
    assert "missing_grant" in review(design, **dict(common, method="absent"))["issues"]
    external = dict(common, method="specialist IV", route="external", period="quarter",
                    available=["demand", "supply shifter"], authorized=True)
    assert review(design, evidence="Simultaneous equations", **external)["status"] == "reviewable"
    with pytest.raises(ValueError):
        review(replace(design, identification=" "), **common)
    with pytest.raises(ValueError):
        review(design, **dict(common, route="stop"))
    with pytest.raises(ValueError):
        review(design, **dict(common, available="demand"))
