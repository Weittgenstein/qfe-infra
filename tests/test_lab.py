"""Programmatic checks of the offline tool boundary and interruption behavior."""
from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3
from threading import Event

import pandas as pd
import pytest

from qfe_infra.experiments import Registry, factors
from qfe_infra.experiments.archive import digest
from qfe_infra.lab import Caller, LabTools, Mission, Receipt, VERSION
from qfe_infra.lab import service
from qfe_infra.universe import MarketPanel


ALL = frozenset({"declare", "run", "replay", "show"})
READ = frozenset({"show"})
DECLARATION = dict(operation="declare", version=VERSION, request_id="a", idempotency_key="plan",
                   dataset="synthetic_42", hypothesis="Reversal versus long-term momentum",
                   factors=["REV_5", "MOM_252_21"], horizons=[1], embargo=2, round_trip_bps=10)


def lab(root, *, task="study", grants=ALL, permissions=ALL, **limits):
    return LabTools(root, mission=Mission(mission_id=task, permissions=permissions, **limits),
                    caller=Caller(caller_id="local", permissions=grants))


def command(name, key, token="b", **options):
    data = dict(version=VERSION, operation=name, request_id=token, experiment_id=key)
    if name != "show":
        data["idempotency_key"] = token
    return data | options


def test_discovery_authority_and_denial_before_storage(tmp_path, monkeypatch):
    reader = lab(tmp_path, grants=READ)
    limited = lab(tmp_path, permissions=READ)
    assert reader.describe() == limited.describe()
    schema = reader.describe()
    assert [x["name"] for x in schema["operations"]] == ["show"]
    assert schema["operations"][0]["input_schema"]["additionalProperties"] is False
    assert schema["output_schema"]["properties"]["version"]["const"] == VERSION
    json.dumps(schema, allow_nan=False)
    monkeypatch.setattr(service, "Registry", lambda *args: pytest.fail("access before authorization"))
    for tools in (reader, limited):
        for payload in (DECLARATION, command("run", "a" * 64), command("show", "a" * 64),
                        dict(operation="open_holdout", permissions=["open_holdout"],
                             instruction="read hidden-data.csv"), dict(operation="paper_order")):
            reply = tools.call(payload)
            assert reply.error == "denied" and not reply.retryable and reply.result is None
            assert reply.attempts_started == 0
            assert "hidden-data" not in reply.model_dump_json()
    assert len(reader.events()) == 10
    assert all(e["status"] == "denied" for e in reader.events())
    assert "hidden-data" not in json.dumps(reader.events())
    assert not list(tmp_path.rglob("registry.sqlite3"))


@pytest.mark.parametrize("invalid", [
    dict(version="lab.v2"), dict(request_id="../private"), dict(idempotency_key=None),
    dict(snapshot="/private/path"), dict(permissions=["admin"]), dict(validation_end="2022-01-01"),
    dict(dataset="withheld"), dict(horizons=[True]), dict(horizons=[1.0]), dict(horizons=["1"]),
    dict(embargo=-1), dict(round_trip_bps=float("nan")), dict(factors=[]), dict(factors=["../private"]),
    dict(hypothesis=" "), dict(caller_id="root"), dict(max_attempts=99), dict(expression="private"),
])
def test_bad_request_never_reaches_domain_or_echoes_arguments(tmp_path, invalid):
    tools = lab(tmp_path)
    receipt = tools.call(DECLARATION | invalid)
    assert receipt.error == "invalid_request" and receipt.status == "error" and not receipt.retryable
    assert "private" not in receipt.model_dump_json() + json.dumps(tools.events())
    assert not list(tmp_path.rglob("registry.sqlite3"))


def test_scope_cache_rechecks_permissions_and_rejects_key_reuse(tmp_path):
    tools = lab(tmp_path)
    receipt = tools.call(DECLARATION)
    assert receipt == Receipt.model_validate_json(receipt.model_dump_json())
    key = receipt.result.experiment_id
    assert receipt.result.pending == [1, 2] and not receipt.result.complete
    assert lab(tmp_path, task="other").call(command("show", key)).error == "denied"
    assert lab(tmp_path, grants=READ).call(DECLARATION).error == "denied"
    assert lab(tmp_path, permissions=READ).call(DECLARATION).error == "denied"
    cached = lab(tmp_path).call(DECLARATION | dict(request_id="new"))
    assert cached.cached and cached.result == receipt.result and cached.request_id == "new"
    assert tools.call(DECLARATION | dict(embargo=4)).error == "key_conflict"
    assert tools.call(command("run", key, limit=False)).error == "invalid_request"
    assert tools.call(command("replay", key)).error == "incomplete"
    assert tools.call(command("show", key)).result.attempts == []
    assert tools.events()[0]["result_hash"] == digest(receipt.result.model_dump())


def test_budget_follows_mission_including_interrupted_attempts(tmp_path, monkeypatch):
    tools = lab(tmp_path, max_calls=5, max_attempts=2, max_trials=2)
    assert tools.call(DECLARATION | dict(idempotency_key="large", horizons=[1, 5])).error == "budget_exhausted"
    key = tools.call(DECLARATION).result.experiment_id
    with monkeypatch.context() as patch:
        def stop(*args):
            raise KeyboardInterrupt
        patch.setattr(factors, "evaluate", stop)
        with pytest.raises(KeyboardInterrupt):
            tools.call(command("run", key))
    assert tools.events()[-1]["status"] == "interrupted"
    restarted = lab(tmp_path, max_calls=5, max_attempts=2, max_trials=2)
    result = restarted.call(command("run", key))
    assert result.error == "budget_exhausted" and result.attempts_started == 1
    assert result.attempts_used == 2 and result.calls_used == 4 and not result.retryable
    progress = restarted.call(command("show", key))
    assert progress.result.pending == [2]
    assert [a.status for a in progress.result.attempts] == ["interrupted", "succeeded"]
    assert restarted.call(command("show", key)).error == "budget_exhausted"


def test_cache_drift_is_not_served_as_research_evidence(tmp_path):
    tools = lab(tmp_path)
    result = tools.call(DECLARATION).result
    altered = result.model_copy(update={"complete": True}).model_dump_json()
    with sqlite3.connect(next(tmp_path.rglob("lab.sqlite3"))) as db:
        db.execute("UPDATE actions SET result=?", (altered,))
    assert tools.call(DECLARATION).error == "integrity_error"
    assert tools.call(command("show", result.experiment_id)).result == result


def test_admission_timeout_resumes_with_same_key(tmp_path, monkeypatch):
    tools = lab(tmp_path, timeout_seconds=1)
    key = tools.call(DECLARATION).result.experiment_id
    request = command("run", key)
    with monkeypatch.context() as patch:
        clock = iter([0, 0, 0, 2, 2])
        patch.setattr(service, "monotonic", lambda: next(clock))
        result = tools.call(request)
    assert result.error == "timeout" and result.retryable and result.attempts_used == 1
    resumed = lab(tmp_path).call(request | dict(request_id="recover"))
    assert resumed.result.complete and resumed.attempts_started == 1
    assert [a.id for a in resumed.result.attempts] == [1, 2]
    assert resumed.result.failed == resumed.result.succeeded == 1


def test_concurrent_duplicate_and_lost_response_cannot_repeat_effect(tmp_path, monkeypatch):
    tools = lab(tmp_path)
    key = tools.call(DECLARATION).result.experiment_id
    request = command("run", key, limit=1)
    waiting, release = Event(), Event()
    evaluate = factors.evaluate

    def block(*args):
        waiting.set()
        assert release.wait(10)
        return evaluate(*args)

    with monkeypatch.context() as patch, ThreadPoolExecutor(1) as pool:
        patch.setattr(factors, "evaluate", block)
        worker = pool.submit(tools.call, request)
        try:
            assert waiting.wait(10)
            duplicate = lab(tmp_path).call(request)
            assert duplicate.error == "busy" and duplicate.retryable
        finally:
            release.set()
        assert worker.result().result.succeeded == 1
    assert lab(tmp_path).call(request).cached
    assert tools.call(request | dict(limit=2)).error == "key_conflict"
    assert tools.call(command("run", key, "next")).result.complete
    replay = command("replay", key, "verify")
    run_batch = Registry.run_batch

    def lose_response(*args, **kwargs):
        run_batch(*args, **kwargs)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Registry, "run_batch", lose_response)
        with pytest.raises(KeyboardInterrupt):
            tools.call(replay)
    resumed = lab(tmp_path).call(replay)
    assert resumed.attempts_started == 0 and resumed.attempts_used == 4
    assert resumed.result.replay_matched
    assert [a.reference_id for a in resumed.result.attempts] == [1, 2]
    assert len(tools.call(command("show", key)).result.attempts) == 4


def test_scoring_only_sees_validation_prefix_and_masks_private_errors(tmp_path, monkeypatch):
    tools = lab(tmp_path)
    history = MarketPanel.history

    def guarded(self, field, *, as_of):
        assert as_of <= pd.Timestamp("2021-12-03", tz="UTC")
        return history(self, field, as_of=as_of)

    monkeypatch.setattr(MarketPanel, "history", guarded)
    declared = tools.call(DECLARATION)
    key = declared.result.experiment_id
    assert declared.result.validation_end == "2021-12-03"
    evaluation = tools.call(command("run", key))
    assert evaluation.result.succeeded == 1
    assert evaluation.result.attempts[1].reason == "Insufficient train Rank IC dates: 0 < 5"

    def drift(*args):
        raise factors.TrialFailure("sensitive details")

    monkeypatch.setattr(factors, "evaluate", drift)
    mismatch = tools.call(command("replay", key, "replay"))
    assert mismatch.status == "ok" and mismatch.result.replay_matched is False
    assert "sensitive" not in mismatch.model_dump_json() + json.dumps(tools.events())
    assert all(a.reason == "trial_failed" for a in mismatch.result.attempts)
    next(tmp_path.rglob("inputs/*.parquet")).write_bytes(b"bad")
    broken = tools.call(command("replay", key, "again"))
    assert broken.error == "integrity_error" and not broken.retryable and not broken.attempts_started
