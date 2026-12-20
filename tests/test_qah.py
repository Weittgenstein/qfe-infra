import json
import sys
from types import SimpleNamespace

import pytest

from qfe_infra.lab import service
from qfe_infra.qah import (Budget, Decision, LocalModel, Scripted, create_mission,
                              mission_status, resume_mission, run_mission)


def trace(root, report):
    return [json.loads(line) for line in (root / report["run_id"] / "trace.jsonl").read_text().splitlines()]


def test_mission_and_alternative_route(tmp_path):
    first = run_mission(tmp_path, Scripted())
    alternate = Scripted(("declare", "show", "batch", "show", "batch", "show", "remaining",
                          "show", "replay", "show", "finish"))
    second = run_mission(tmp_path, alternate)
    assert first["status"] == second["status"] == "completed"
    assert first["run_id"] != second["run_id"]
    assert first["experiment_id"] == second["experiment_id"]
    assert first["evidence"] == second["evidence"]
    assert (first["succeeded"], first["failed"], first["attempts"]) == (4, 2, 12)
    assert first["calls"] == 6 and second["calls"] == 10
    assert first["model_cost_usd"] == first["tokens"] == 0
    events = trace(tmp_path, first)
    actions = [e for e in events if e["kind"] in ("intent", "receipt")]
    assert [e["kind"] for e in actions] == ["intent", "receipt"] * 6
    for i, (request, receipt) in enumerate(zip(actions[::2], actions[1::2]), 1):
        assert request["request_id"] == receipt["request_id"] == f"call{i}"
        assert receipt["event_id"] == i


@pytest.mark.parametrize("action", ["finish", "replay", "open_holdout", "paper_order", "show", "secret"])
def test_bad_action_never_reaches_tools(tmp_path, action):
    report = run_mission(tmp_path, Scripted([action]))
    assert report["status"] == "invalid_action" and report["calls"] == 0
    assert "secret" not in json.dumps(trace(tmp_path, report))


@pytest.mark.parametrize("limits,calls,attempts", [
    (dict(steps=1), 1, 0), (dict(calls=0), 0, 0), (dict(attempts=1), 1, 0),
    (dict(attempts=11), 4, 6), (dict(seconds=1e-20), 0, 0),
])
def test_budget_stops_before_effect(tmp_path, limits, calls, attempts):
    report = run_mission(tmp_path, Scripted(), budget=Budget(**limits))
    assert report["status"] == "budget_exhausted"
    assert (report["calls"], report["attempts"]) == (calls, attempts)


def test_model_contract_and_tool_denial(tmp_path):
    class Adapter:
        def decide(self, state):
            return self.reply

    model = Adapter()
    for reply, status in [
        (dict(action="declare", tokens=5000), "budget_exhausted"),
        (dict(action="declare", tokens=1, dataset="private"), "invalid_action"),
        (dict(action="stop", tokens=1), "stopped"),
    ]:
        model.reply = reply
        report = run_mission(tmp_path, model)
        assert report["status"] == status and report["calls"] == 0
    denied = run_mission(tmp_path, Scripted(), read_only=True)
    assert denied["status"] == "denied" and denied["calls"] == 1


@pytest.mark.parametrize("reply,status,charged,known", [
    (dict(action="declare", tokens=3, dataset="private"), "invalid_action", 3, True),
    (Decision.model_construct(action=None, tokens=4), "invalid_action", 4, True),
    (dict(action=None, tokens=7), "budget_exhausted", 7, True),
    (dict(action="stop", tokens=5), "stopped", 5, True),
    (dict(action="declare", tokens=-1), "invalid_action", 0, False),
    (dict(action="declare", tokens=True), "invalid_action", 0, False),
    (dict(action="declare"), "invalid_action", 0, False),
])
def test_usage_is_independent_of_action_validity(tmp_path, reply, status, charged, known):
    calls = []

    class Adapter:
        def decide(self, view):
            calls.append(view.tokens_left)
            return reply

    model = Adapter()
    result = run_mission(tmp_path, model, budget=Budget(tokens=5))
    assert result["status"] == status and result["calls"] == 0 and result["steps"] == 1
    assert result["tokens"] == charged and result["tokens_complete"] is known
    assert resume_mission(tmp_path, result["mission_id"], model) == result and calls == [5]
    assert "private" not in json.dumps(trace(tmp_path, result))


def test_interrupted_inference_retains_known_prefix_without_retry(tmp_path):
    calls = []

    class Interrupted:
        def decide(self, view):
            calls.append(view.tokens_left)
            if len(calls) == 1:
                return Decision(action="declare", tokens=3)
            raise KeyboardInterrupt

    model = Interrupted()
    mid = create_mission(tmp_path, model, budget=Budget(tokens=5))
    with pytest.raises(KeyboardInterrupt):
        resume_mission(tmp_path, mid, model)
    pending = mission_status(tmp_path, mid)
    assert pending["phase"] == "inference" and not pending["tokens_complete"]
    result = resume_mission(tmp_path, mid, model)
    assert result["status"] == "unknown_inference" and result["tokens"] == 3
    assert not result["tokens_complete"] and result["steps"] == 2 and result["calls"] == 1
    assert resume_mission(tmp_path, mid, model) == result and calls == [5, 2]


def test_unreadable_usage_never_reaches_the_log(tmp_path):
    class Damaged:
        @property
        def tokens(self):
            raise RuntimeError("private adapter detail")

        def decide(self, view):
            return self

    report = run_mission(tmp_path, Damaged())
    assert report["status"] == "invalid_action" and report["calls"] == 0
    assert not report["tokens_complete"] and report["tokens"] == 0
    assert "private adapter detail" not in json.dumps([report, trace(tmp_path, report)])


def test_local_prompt_refusal_and_missing_choice_have_distinct_costs(tmp_path, monkeypatch):
    calls = []

    def completion(*args, **kwargs):
        calls.append(args)
        return {"choices": [], "usage": {"total_tokens": 2}}

    grammar = SimpleNamespace(from_string=lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, "llama_cpp", SimpleNamespace(LlamaGrammar=grammar))
    model = LocalModel.__new__(LocalModel)
    model.llm = SimpleNamespace(tokenize=lambda *args, **kwargs: [1], n_ctx=lambda: 512,
                                create_completion=completion)

    class Adapter:
        def decide(self, view):
            return model.choose("prompt", {"A": "declare"}, view.tokens_left)

    small = run_mission(tmp_path, Adapter(), budget=Budget(tokens=1))
    assert small["status"] == "budget_exhausted" and not calls
    assert small["tokens"] == 0 and small["tokens_complete"]
    result = run_mission(tmp_path, Adapter(), budget=Budget(tokens=2))
    assert result["status"] == "invalid_action" and result["calls"] == 0
    assert result["tokens"] == 2 and result["tokens_complete"] and len(calls) == 1


def test_retry_same_action_once(tmp_path, monkeypatch):
    dispatch = service.LabTools._dispatch
    keys = []

    def busy_once(self, db, event, request, deadline):
        if request.operation == "declare":
            keys.append(request.idempotency_key)
            if len(keys) == 1:
                raise service.ExperimentBusy()
        return dispatch(self, db, event, request, deadline)

    monkeypatch.setattr(service.LabTools, "_dispatch", busy_once)
    report = run_mission(tmp_path, Scripted())
    assert report["status"] == "completed" and report["calls"] == 7
    assert keys == ["step1", "step1"]


def test_no_success_with_corrupt_evidence(tmp_path, monkeypatch):
    call = service.LabTools.call

    def tamper(self, payload):
        receipt = call(self, payload)
        if receipt.operation == "replay":
            receipt.result.attempts.clear()
        return receipt

    monkeypatch.setattr(service.LabTools, "call", tamper)
    report = run_mission(tmp_path, Scripted())
    assert report["status"] == "evidence_mismatch"


@pytest.mark.parametrize("corruption", ["cost", "event", "digest"])
def test_check_final_receipt_against_lab_journal(tmp_path, monkeypatch, corruption):
    call = service.LabTools.call

    def tamper(self, payload):
        receipt = call(self, payload)
        if receipt.operation == "show" and receipt.attempts_used == 12:
            if corruption == "cost":
                return receipt.model_copy(update={"attempts_used": 0})
            if corruption == "event":
                return receipt.model_copy(update={"event_id": 1})
            result = receipt.result.model_copy(update={"embargo": 0})
            return receipt.model_copy(update={"result": result})
        return receipt

    monkeypatch.setattr(service.LabTools, "call", tamper)
    report = run_mission(tmp_path, Scripted())
    assert report["status"] == "evidence_mismatch"
    assert report["attempts"] == 12
