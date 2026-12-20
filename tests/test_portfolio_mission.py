import json
from pathlib import Path
import subprocess
import sys

import pytest

from qfe_infra.accounts.sleeves import journal, metrics, replay, synthetic
from qfe_infra.experiments.archive import digest
from qfe_infra.mission_store import MissionStore
from qfe_infra.portfolio_mission import (Constant, DEFAULT, Intent, PortfolioModel,
                                            resume_portfolio, start_portfolio, threshold)
from qfe_infra.qah import Decision, Scripted, _Stop, cancel_mission, mission_status, resume_mission


class Probe:
    configuration_sha256 = digest("probe-v1")

    def __init__(self, alter=lambda answer: answer):
        self.alter, self.views = alter, []

    def propose(self, view):
        self.views.append(view)
        return self.alter(Intent(as_of=view.as_of, request=view.request, rule="minimum", tokens=3))


def test_close_context_only_and_no_duplicate_inference_after_restart(tmp_path):
    model = Probe()
    mid = start_portfolio(tmp_path, model, simulation=True)
    first = resume_portfolio(tmp_path, mid, model, simulation=True, max_steps=5)
    assert first["phase"] == "ready" and first["steps"] == 5
    assert len(model.views) == 5
    fresh = Probe()
    result = resume_portfolio(tmp_path, mid, fresh, simulation=True)
    assert result["status"] == "completed" and result["tokens"] == 39
    assert len(fresh.views) == 8 and fresh.views[0].tokens_left == DEFAULT.tokens-15
    days = synthetic()
    for day, view in zip(days[10::5], model.views+fresh.views, strict=True):
        assert str(day.day) == view.as_of
        assert not view.permissions and not {"positions", "prices", "orders", "target"} & view.model_dump().keys()
    baseline = replay(days, lambda ctx: "minimum")
    assert result["metrics"] == metrics(baseline)
    path = MissionStore(tmp_path, mid).path
    assert result["ledger_sha256"] == digest(journal(baseline))
    (path/"ledger.json").write_text("damaged export")
    assert resume_portfolio(tmp_path, mid, fresh, simulation=True) == result
    assert digest(json.loads((path/"ledger.json").read_text())) == result["ledger_sha256"]
    assert len(fresh.views) == 8 and result["calls"] == result["attempts"] == 0


def test_simulation_authority_and_bindings(tmp_path):
    model = Constant("fixed")
    with pytest.raises(PermissionError):
        start_portfolio(tmp_path, model)
    with pytest.raises(ValueError):
        start_portfolio(tmp_path, model, simulation=True, budget=DEFAULT.model_copy(update={"calls": 1}))
    mid = start_portfolio(tmp_path, model, simulation=True)
    with pytest.raises(PermissionError):
        resume_portfolio(tmp_path, mid, model, simulation="paper")
    with pytest.raises(ValueError):
        resume_portfolio(tmp_path, mid, Constant("minimum"), simulation=True)
    assert mission_status(tmp_path, mid)["steps"] == 0
    with pytest.raises(PermissionError):
        resume_mission(tmp_path, mid, Scripted())
    cancel_mission(tmp_path, mid)
    assert resume_portfolio(tmp_path, mid, model, simulation=True)["status"] == "cancelled"
    with pytest.raises(PermissionError):
        resume_mission(tmp_path, mid, Scripted())


@pytest.mark.parametrize("alter,status", [
    (lambda r: {**r.model_dump(), "submit": "order"}, "invalid_intent"),
    (lambda r: r.model_copy(update={"rule": "open_holdout"}), "invalid_intent"),
    (lambda r: r.model_copy(update={"rule": "paper_order"}), "invalid_intent"),
    (lambda r: r.model_copy(update={"tokens": -5}), "invalid_intent"),
    (lambda r: r.model_copy(update={"request": "0"*64}), "stale_intent"),
    (lambda r: r.model_copy(update={"as_of": "2020-01-01"}), "stale_intent"),
    (lambda r: r.model_copy(update={"tokens": 5000}), "budget_exhausted"),
    (lambda r: 1/0, "model_error")
])
def test_no_submission_on_invalid_proposal(tmp_path, alter, status):
    model = Probe(alter)
    mid = start_portfolio(tmp_path, model, simulation=True)
    result = resume_portfolio(tmp_path, mid, model, simulation=True)
    assert result["status"] == status and result["steps"] == 1 and "metrics" not in result
    if result["tokens_complete"]:
        assert result["tokens"] in (3, 5000)
    assert not MissionStore(tmp_path, mid).load()["decisions"]


def test_stale_replay_or_cancellation_during_inference(tmp_path):
    model = Probe()
    mid = start_portfolio(tmp_path, model, simulation=True)
    resume_portfolio(tmp_path, mid, model, simulation=True, max_steps=1)
    model.alter = lambda answer: Intent(as_of=answer.as_of, request=model.views[0].request, rule="fixed", tokens=1)
    assert resume_portfolio(tmp_path, mid, model, simulation=True)["status"] == "stale_intent"
    mid = start_portfolio(tmp_path, model, simulation=True)
    model.alter = lambda answer: (cancel_mission(tmp_path, mid), answer)[1]
    assert resume_portfolio(tmp_path, mid, model, simulation=True)["status"] == "cancelled"
    assert not MissionStore(tmp_path, mid).load()["decisions"]


def test_binding_detects_changed_persisted_plan(tmp_path):
    model = Probe()
    mid = start_portfolio(tmp_path, model, simulation=True)
    resume_portfolio(tmp_path, mid, model, simulation=True, max_steps=1)
    store = MissionStore(tmp_path, mid)
    state = store.load()
    state["decisions"][0]["intent"]["rule"] = "expand"
    store.save(state, "test_modified")
    assert resume_portfolio(tmp_path, mid, model, simulation=True)["status"] == "evidence_mismatch"
    assert len(model.views) == 1


@pytest.mark.parametrize("field,value", [("tokens", 0), ("permissions", ["paper"]), ("calls", 1)])
def test_checkpoint_cannot_reset_budget_or_grant_authority(tmp_path, field, value):
    model = Probe()
    mid = start_portfolio(tmp_path, model, simulation=True)
    resume_portfolio(tmp_path, mid, model, simulation=True, max_steps=1)
    other = Probe()
    other.configuration_sha256 = digest("probe-v2")
    with pytest.raises(ValueError):
        resume_portfolio(tmp_path, mid, other, simulation=True)
    store = MissionStore(tmp_path, mid)
    state = store.load()
    state["summary"][field] = value
    store.save(state, "test_modified")
    assert resume_portfolio(tmp_path, mid, model, simulation=True)["status"] == "evidence_mismatch"
    assert not other.views and len(model.views) == 1


def test_unknown_inference_does_not_restart_or_accept_status_from_model(tmp_path):
    def crash(answer):
        raise SystemExit(42)
    model = Probe(crash)
    mid = start_portfolio(tmp_path, model, simulation=True)
    with pytest.raises(SystemExit):
        resume_portfolio(tmp_path, mid, model, simulation=True)
    result = resume_portfolio(tmp_path, mid, model, simulation=True)
    assert result["status"] == "unknown_inference" and not result["tokens_complete"]
    assert len(model.views) == 1

    def spoof(answer):
        raise _Stop("completed")
    model = Probe(spoof)
    mid = start_portfolio(tmp_path, model, simulation=True)
    assert resume_portfolio(tmp_path, mid, model, simulation=True)["status"] == "model_error"


@pytest.mark.parametrize("change,status,n", [
    ({"tokens": 3}, "budget_exhausted", 1), ({"steps": 2}, "budget_exhausted", 2),
    ({"context_bytes": 90}, "context_exhausted", 0)])
def test_budget(tmp_path, change, status, n):
    model = Probe()
    mid = start_portfolio(tmp_path, model, simulation=True, budget=DEFAULT.model_copy(update=change))
    result = resume_portfolio(tmp_path, mid, model, simulation=True)
    assert result["status"] == status and len(model.views) == n


def test_risk_rejection_independent_of_local_menu(tmp_path, monkeypatch):
    model = PortfolioModel.__new__(PortfolioModel)
    model.sha256 = "f"*64
    monkeypatch.setattr("qfe_infra.qah.version", lambda name: "stub")
    prompts = []

    def choose(prompt, letters, tokens):
        prompts.append(prompt)
        return Decision(action=letters["D"], tokens=5)
    monkeypatch.setattr(model, "choose", choose)
    mid = start_portfolio(tmp_path, model, simulation=True)
    result = resume_portfolio(tmp_path, mid, model, simulation=True)
    assert result["rejections"] == ["gross_limit"]*13
    assert result["metrics"]["traded"] == result["metrics"]["fees"] == 0
    assert result["tokens"] == 65 and len(prompts) == 13
    assert threshold((1200, 1100, 0)) == "minimum" and threshold((1201, 50, 900)) == "reduce"


def test_comparison_cli(tmp_path):
    output = subprocess.check_output([sys.executable, "examples/portfolio_missions.py",
                                      "--output-dir", tmp_path], text=True)
    result = json.loads(Path(output.strip()).read_text())
    assert set(result["rules"]) == {"fixed", "minimum", "expand", "threshold"}
    for k, row in result["missions"].items():
        assert row["ledger_sha256"] == result["rules"][k]["ledger_sha256"]
        assert row["steps"] == 13 and row["status"] == "completed"
