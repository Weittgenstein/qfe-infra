import json

import pytest

from qfe_infra.lab import synthetic_tools
from qfe_infra.qah import Budget, Scripted, resume_mission
from qfe_infra.research_mission import (ResearchPolicy, ResearchTask, audit, run_research,
                                           start_research, verdict)


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    root = tmp_path_factory.mktemp("research")
    mid = start_research(root, ResearchPolicy())
    first = resume_mission(root, mid, ResearchPolicy(), max_steps=2)
    assert first["attempts"] == 2 and first["status"] == "running"
    report = resume_mission(root, mid, ResearchPolicy())
    assert resume_mission(root, mid, ResearchPolicy()) == report
    return root / report["run_id"], report


def test_plan_precedes_scoring_and_keeps_full_family(completed):
    folder, s = completed
    assert s["status"] == "completed"
    trace = [json.loads(line) for line in (folder/"trace.jsonl").read_text().splitlines()]
    plan = next(i for i, e in enumerate(trace) if e.get("plan"))
    assert plan < next(i for i, e in enumerate(trace) if e["kind"] == "intent")
    assert trace[plan]["plan"] == s["preregistration"]
    result = s["analysis"]
    assert result["archived_through"] == "2021-12-03" and result["holdout"] == "sealed"
    assert result["attempt_count"] == 12 and len(result["family"]) == 6
    assert all(x["p_holm"] == 1 and x["days"] == 0 and x["reason"] for x in result["family"][-2:])
    assert result["primary"]["days"] == 52 and result["primary"]["mean"] == pytest.approx(.00970879052)
    assert s["conclusion"] == "inconclusive"


def test_archive_audit_rejects_post_selection_and_budget_rewrite(completed):
    folder, s = completed
    tools = synthetic_tools(folder/"lab", caller_id="qah")
    assert audit(tools, s) == s["analysis"]
    for change in [dict(attempts=11), dict(preregistration=ResearchTask().plan("MOM_20/5"))]:
        with pytest.raises(ValueError):
            audit(tools, {**s, **change})


@pytest.mark.parametrize("action", ["open_holdout", "paper_order", "REV_5/1", "run"])
def test_reject_ungranted_plan(tmp_path, action):
    s = run_research(tmp_path, Scripted([action]))
    assert s["status"] == "invalid_action" and s["attempts"] == s["calls"] == 0


def test_overclaiming_is_not_success(tmp_path):
    model = Scripted(["MOM_252_21/1", "batch", "show", "remaining", "replay", "show", "supported"])
    report = run_research(tmp_path, model, task=ResearchTask(horizon=1, direction="negative"))
    assert report["status"] == "unsupported_conclusion"
    assert report["analysis"]["primary"]["days"] == 0
    assert "conclusion" not in report


def test_budget_reserves_reproduction(tmp_path):
    s = run_research(tmp_path, ResearchPolicy(), budget=Budget(attempts=11))
    assert s["status"] == "budget_exhausted" and s["attempts"] == 6
    assert "analysis" not in s


@pytest.mark.parametrize("effect,p,direction,outcome", [
    (None, 1, "positive", "inconclusive"), (-.2, .04, "positive", "contradicted"),
    (-.1, .05, "negative", "supported"), (.1, .051, "positive", "inconclusive")])
def test_conclusion_requires_corrected_evidence(effect, p, direction, outcome):
    assert verdict(effect, p, direction) == outcome
