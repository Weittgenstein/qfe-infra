"""Real worker process loss and reconnect with the same host permissions."""
from datetime import datetime, timedelta, timezone
import json
import sqlite3
import subprocess
import sys

import pytest

from qfe_infra import qah
from qfe_infra.coordination import ReviewPair
from qfe_infra.experiments.archive import digest
from qfe_infra.experiments.registry import ExperimentBusy
from qfe_infra.lab import service, synthetic_tools
from qfe_infra.mission_store import MissionStore
from qfe_infra.qah import Budget, Scripted, cancel_mission, create_mission, mission_status, resume_mission
from qfe_infra.research_mission import ResearchPolicy, start_research


KILL = """
import os, sys
from qfe_infra.lab import LabTools
from qfe_infra.experiments import Registry
from qfe_infra.qah import resume_mission, Scripted
root, mid, point = sys.argv[1:]
call, dispatch = LabTools.call, LabTools._dispatch

def crash_call(self, payload):
    if payload["operation"] == "run" and point == "before":
        os._exit(23)
    receipt = call(self, payload)
    if payload["operation"] == "run" and point == "after":
        os._exit(23)
    return receipt

def crash_dispatch(self, db, event, request, deadline):
    result = dispatch(self, db, event, request, deadline)
    if request.operation == "run" and point == "committed":
        os._exit(23)
    return result

batch, attempt = Registry.run_batch, Registry._attempt

def crash_registry(self, *a, **kw):
    result = batch(self, *a, **kw)
    if point == "registry":
        os._exit(23)
    return result

def crash_partial(self, *a, **kw):
    result = attempt(self, *a, **kw)
    if point == "partial":
        os._exit(23)
    return result

Registry.run_batch, Registry._attempt = crash_registry, crash_partial
LabTools.call, LabTools._dispatch = crash_call, crash_dispatch
resume_mission(root, mid, Scripted())
"""


def interrupt(root, point):
    mid = create_mission(root, Scripted())
    child = subprocess.run([sys.executable, "-c", KILL, str(root), mid, point], timeout=30)
    assert child.returncode == 23
    status = mission_status(root, mid)
    assert status["phase"] == "intent" and status["steps"] == 2
    return mid


@pytest.mark.parametrize("point", ["before", "registry", "committed", "after"])
def test_process_death_and_exactly_one_effect(tmp_path, point):
    mid = interrupt(tmp_path, point)
    path = MissionStore(tmp_path, mid).path
    lab = synthetic_tools(path / "lab", caller_id="qah")
    assert len(lab.events()) == (1 if point == "before" else 2)
    report = resume_mission(tmp_path, mid, Scripted())
    assert report["status"] == "completed" and report["mission_id"] == mid
    assert report["attempts"] == 12 and report["calls"] == len(lab.events()) == 6
    assert [a["id"] for a in report["evidence"]] == list(range(1, 13))
    assert sum(a["attempts"] for a in lab.events()) == 12
    trace = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
    assert sum(e.get("recovered", False) for e in trace) == int(point != "before")
    with sqlite3.connect(next(path.rglob("registry.sqlite3"))) as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone() == (12,)
    assert resume_mission(tmp_path, mid, Scripted()) == mission_status(tmp_path, mid) == report
    assert len(lab.events()) == 6


def test_cancellation_during_call_and_after_commit(tmp_path, monkeypatch):
    mid = create_mission(tmp_path, Scripted())
    call = service.LabTools.call

    def cancel(self, payload):
        result = call(self, payload)
        if payload["operation"] == "run":
            assert cancel_mission(tmp_path, mid)["cancel_requested"]
        return result

    monkeypatch.setattr(service.LabTools, "call", cancel)
    report = resume_mission(tmp_path, mid, Scripted())
    assert report["status"] == "cancelled" and report["attempts"] == report["calls"] == 2
    assert cancel_mission(tmp_path, mid) == report


@pytest.mark.parametrize("point", ["before", "after"])
def test_cancel_while_worker_absent(tmp_path, point):
    mid = interrupt(tmp_path, point)
    cancel_mission(tmp_path, mid)
    report = resume_mission(tmp_path, mid, Scripted())
    assert report["status"] == "cancelled"
    assert report["attempts"] == (0 if point == "before" else 2)
    assert report["calls"] == (1 if point == "before" else 2)


def test_expiry_or_budget_across_idle_time(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    expiring = create_mission(tmp_path, Scripted(), expires_at=now+timedelta(seconds=20))
    limited = create_mission(tmp_path, Scripted(), budget=Budget(seconds=25.))
    for mid in (expiring, limited):
        assert resume_mission(tmp_path, mid, Scripted(), max_steps=1)["calls"] == 1
    monkeypatch.setattr(qah, "time", lambda: now.timestamp()+30)
    assert resume_mission(tmp_path, expiring, Scripted())["status"] == "expired"
    assert resume_mission(tmp_path, limited, Scripted())["status"] == "budget_exhausted"


def test_reconnect_preserves_constraints_and_one_writer(tmp_path):
    mid = create_mission(tmp_path, Scripted(), budget=Budget(calls=2))
    with MissionStore(tmp_path, mid).writer(), pytest.raises(ExperimentBusy):
        resume_mission(tmp_path, mid, Scripted())
    with pytest.raises(ValueError, match="Adapter"):
        resume_mission(tmp_path, mid, Scripted(["stop"]))
    with pytest.raises(PermissionError):
        resume_mission(tmp_path, mid, Scripted(), read_only=True)
    for i in [1, 2]:
        step = resume_mission(tmp_path, mid, Scripted(), max_steps=1)
        assert step["steps"] == step["calls"] == i
    report = resume_mission(tmp_path, mid, Scripted())
    assert report["status"] == "budget_exhausted" and report["attempts"] == 2
    assert report["steps"] == 3 and report["calls"] == 2


@pytest.mark.parametrize("kind", ["other.v1", None, ""])
def test_unrecognized_kind_fails_closed_before_terminal_export(tmp_path, kind):
    mid = create_mission(tmp_path, Scripted())
    store = MissionStore(tmp_path, mid)
    state = store.load()
    state["summary"].update(kind=kind, status="completed")
    store.save(state, "terminal", status="completed")
    for operation in (mission_status, cancel_mission):
        with pytest.raises(PermissionError):
            operation(tmp_path, mid)
    with pytest.raises(PermissionError):
        resume_mission(tmp_path, mid, Scripted())
    assert not (store.path / "summary.json").exists()


def test_untagged_checkpoint_requires_legacy_research_shape(tmp_path):
    mid = create_mission(tmp_path, Scripted(["stop"]))
    store = MissionStore(tmp_path, mid)
    state = store.load()
    assert state["summary"].pop("kind") == "qah.v1"
    for field in ("versions", "package_sha256", "tokens_complete"):
        state["summary"].pop(field)
    store.save(state, "legacy")
    assert resume_mission(tmp_path, mid, Scripted(["stop"]))["status"] == "stopped"
    state.pop("read_only")
    store.save(state, "other_untagged")
    with pytest.raises(PermissionError):
        cancel_mission(tmp_path, mid)
    assert not store.cancelled()


@pytest.mark.parametrize("change", ["versions", "package_sha256", "legacy_source"])
def test_incompatible_recovery_preserves_original_mission(tmp_path, monkeypatch, change):
    mid = create_mission(tmp_path, Scripted())
    resume_mission(tmp_path, mid, Scripted(), max_steps=1)
    store = MissionStore(tmp_path, mid)
    before = store.load()
    if change == "legacy_source":
        for field in ("kind", "versions", "tokens_complete"):
            before["summary"].pop(field)
        store.save(before, "legacy")
    field = "versions" if change == "versions" else "package_sha256"
    current = qah.revision()
    current[field] = {"python": "different"} if field == "versions" else "0" * 64
    with monkeypatch.context() as patch:
        patch.setattr(qah, "revision", lambda: current)
        with pytest.raises(ValueError, match=field):
            resume_mission(tmp_path, mid, Scripted())
    assert store.load() == before
    assert resume_mission(tmp_path, mid, Scripted(), max_steps=1)["calls"] == 2


def test_invalid_grant_and_budget_fail_before_writing(tmp_path):
    with pytest.raises(ValueError, match="read_only"):
        create_mission(tmp_path, Scripted(), read_only=0)
    with pytest.raises(ValueError, match="tokens"):
        create_mission(tmp_path, Scripted(), budget=Budget().model_copy(update={"tokens": -1}))
    assert not list(tmp_path.iterdir())
    mid = create_mission(tmp_path, Scripted())
    with pytest.raises(ValueError, match="read_only"):
        resume_mission(tmp_path, mid, Scripted(), read_only="")
    assert mission_status(tmp_path, mid)["steps"] == 0


class Custom:
    def __init__(self):
        self.calls = 0
        self.secret = "never-persist-this"

    def decide(self, state):
        self.calls += 1
        return dict(action="declare" if self.calls == 1 else "stop", tokens=0)


class Configured(Custom):
    configuration_sha256 = digest("custom-v1")


def test_no_configuration_binds_the_same_instance_without_its_state(tmp_path):
    model = Custom()
    mid = create_mission(tmp_path, model)
    assert resume_mission(tmp_path, mid, model, max_steps=1)["steps"] == 1
    with pytest.raises(ValueError, match="Adapter"):
        resume_mission(tmp_path, mid, Custom())
    assert resume_mission(tmp_path, mid, model)["status"] == "stopped"
    assert model.calls == 2
    store = MissionStore(tmp_path, mid)
    assert model.secret.encode() not in store.database.read_bytes()


def test_custom_binding_covers_configuration_type_and_nested_reviewer(tmp_path):
    model = Configured()
    other = Configured()
    other.configuration_sha256 = digest("custom-v2")
    mid = create_mission(tmp_path, model)
    changed = [other, type("Configured", (Configured,), {"__module__": "another"})(),
               type("Configured", (Configured,), {"__qualname__": "Another.Configured"})()]
    for adapter in changed:
        with pytest.raises(ValueError, match="Adapter"):
            resume_mission(tmp_path, mid, adapter)
        assert adapter.calls == 0
    assert resume_mission(tmp_path, mid, Configured(), max_steps=1)["calls"] == 1
    mid = start_research(tmp_path, ReviewPair(ResearchPolicy(), model))
    with pytest.raises(ValueError, match="Adapter"):
        resume_mission(tmp_path, mid, ReviewPair(ResearchPolicy(), other))
    assert mission_status(tmp_path, mid)["steps"] == 0


def test_class_name_cannot_replace_builtin_or_legacy_adapter(tmp_path):
    spoof = type("Scripted", (Configured,), {})()
    mid = create_mission(tmp_path, Scripted())
    with pytest.raises(ValueError, match="Adapter"):
        resume_mission(tmp_path, mid, spoof)
    impostor = type("ResearchPolicy", (Configured,), {})()
    mid = start_research(tmp_path, impostor)
    with pytest.raises(ValueError, match="Adapter"):
        resume_mission(tmp_path, mid, ResearchPolicy())
    mid = create_mission(tmp_path, Configured())
    store = MissionStore(tmp_path, mid)
    state = store.load()
    state["summary"].pop("kind")
    state["summary"].pop("custom_adapter")
    store.save(state, "legacy")
    with pytest.raises(ValueError, match="Adapter"):
        resume_mission(tmp_path, mid, Configured())
    assert cancel_mission(tmp_path, mid)["cancel_requested"]


def test_invalid_configuration_rejected_before_creating_a_mission(tmp_path):
    model = Configured()
    model.configuration_sha256 = model.secret
    with pytest.raises(ValueError, match="configuration_sha256") as exc:
        create_mission(tmp_path, model)
    assert model.secret not in str(exc.value) and not list(tmp_path.iterdir())


@pytest.mark.parametrize("mid", ["../", "m_../../tmp", "", None, "m_"+"0"*32])
def test_invalid_reconnect(tmp_path, mid):
    with pytest.raises(ValueError):
        mission_status(tmp_path, mid)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("table", ["checkpoint", "log", "events"])
def test_tamper_rejected_before_new_effect(tmp_path, table):
    mid = create_mission(tmp_path, Scripted())
    resume_mission(tmp_path, mid, Scripted(), max_steps=1)
    store = MissionStore(tmp_path, mid)
    lab = next(store.path.rglob("lab.sqlite3"))
    if table == "events":
        with sqlite3.connect(lab) as db:
            db.execute("UPDATE events SET attempts=1")
        assert resume_mission(tmp_path, mid, Scripted())["status"] == "evidence_mismatch"
    else:
        with sqlite3.connect(store.database) as db:
            db.execute("UPDATE checkpoint SET state='{}'" if table == "checkpoint" else "DELETE FROM log WHERE seq=2")
        with pytest.raises(ValueError):
            resume_mission(tmp_path, mid, Scripted())
    with sqlite3.connect(lab) as db:
        assert db.execute("SELECT count(*) FROM events").fetchone() == (1,)


def test_recovery_lost_or_conflicting_receipt(tmp_path):
    mid = interrupt(tmp_path, "after")
    store = MissionStore(tmp_path, mid)
    payload = store.load()["request"]
    tools = synthetic_tools(store.path / "lab", caller_id="qah")
    with pytest.raises(ValueError):
        tools.recover(dict(payload, limit=4))
    with pytest.raises(ValueError):
        synthetic_tools(store.path / "lab", caller_id="qah", read_only=True).recover(payload)
    with sqlite3.connect(next(store.path.rglob("lab.sqlite3"))) as db:
        db.execute("UPDATE recovery SET checksum='bad' WHERE event_id=2")
    report = resume_mission(tmp_path, mid, Scripted())
    assert report["status"] == "unknown_effect" and report["attempts"] == 2
    assert len(tools.events()) == 2


def test_partial_registry_batch_never_redispatched(tmp_path):
    mid = interrupt(tmp_path, "partial")
    report = resume_mission(tmp_path, mid, Scripted())
    assert report["status"] == "unknown_effect" and report["attempts"] == 1
    assert resume_mission(tmp_path, mid, Scripted()) == report
    with sqlite3.connect(next(tmp_path.rglob("registry.sqlite3"))) as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone() == (1,)


def test_missing_return_after_commit_recovers_without_retry(tmp_path, monkeypatch):
    call = service.LabTools.call

    def lost(self, request):
        receipt = call(self, request)
        if request["operation"] == "replay":
            raise ConnectionError("lost return")
        return receipt

    monkeypatch.setattr(service.LabTools, "call", lost)
    report = qah.run_mission(tmp_path, Scripted())
    assert report["status"] == "completed"
    assert report["attempts"] == 12 and report["calls"] == 6


def test_bad_cached_result_on_interrupted_event(tmp_path):
    mid = interrupt(tmp_path, "committed")
    with sqlite3.connect(next(tmp_path.rglob("lab.sqlite3"))) as db:
        db.execute("UPDATE actions SET result_hash='bad' WHERE operation='run'")
    report = resume_mission(tmp_path, mid, Scripted())
    assert report["status"] == "unknown_effect" and report["attempts"] == 2
