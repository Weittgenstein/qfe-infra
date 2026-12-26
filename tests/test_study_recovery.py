"""Lose a process on either side of each commit. Inspect the two journals independently."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from qfe_infra import study_recovery as study
from qfe_infra.evidence_memory import EvidenceMemory, Record, reference
from qfe_infra.mission_store import MissionStore

GRANT = ("research",)
STAMP = datetime(2024, 2, 1, tzinfo=timezone.utc)
PAYLOAD = b"sample statistics"


def plan(**kwargs):
    defaults = dict(steps=("controls", "prices"), specification_sha256="a"*64,
                    attempts=2, seconds=90., repeatable=True)
    return study.Plan(**(defaults | kwargs))


def compute(mid, step):
    row = Record(mission_id=mid, source_id=step, topic="price", kind="statistics",
                 finding="inconclusive", observed_at=STAMP, published_at=STAMP,
                 available_at=STAMP, received_at=STAMP)
    return row, PAYLOAD


def forbidden(*args):
    pytest.fail("A confirmed or unauthorized calculation must never run")


# The process dies without Python cleanup. A receipt time chosen here cannot
# be regenerated in the parent. The parent must recover it from the journal.
CRASH = """
import os
import sys
from datetime import datetime, timezone, timedelta
from qfe_infra.study_recovery import Plan, resume
from qfe_infra.mission_store import MissionStore
from qfe_infra.evidence_memory import Record
root, mid, plan, point = sys.argv[1:]
# Set the pre-expiry instant explicitly in expiry tests. Wall clock corrections
# on the host must not race the process crash we intend to inject.
spec = Plan.model_validate_json(plan)
if spec.expires_at:
    import qfe_infra.study_recovery as study
    stamp = spec.expires_at - timedelta(seconds=43)
    study.time = lambda: stamp.timestamp()

def compute(mid, step):
    t = stamp if spec.expires_at else datetime.now(timezone.utc)
    return (Record(mission_id=mid, source_id=step, topic="price", kind="statistics",
                   finding="inconclusive", observed_at=t, published_at=t,
                   available_at=t, received_at=t), b"sample statistics")

save = MissionStore.save
def interrupted(self, state, kind, **fields):
    if point == "before_"+kind:
        os._exit(23)
    save(self, state, kind, **fields)
    if point == "after_"+kind:
        os._exit(23)

MissionStore.save = interrupted
resume(root, mid, spec, compute, permissions=("research",))
"""


def crash(root, spec, point):
    mid = study.create(root, spec, permissions=GRANT)
    proc = subprocess.run([sys.executable, "-I", "-c", CRASH, str(root), mid, spec.model_dump_json(), point],
                          cwd=root, timeout=30)
    assert proc.returncode == 23
    return MissionStore(root, mid)


def observations(store):
    with sqlite3.connect(store.path / "evidence.sqlite3") as db:
        return db.execute("SELECT source,metadata,payload,ref FROM citations ORDER BY source").fetchall()


@pytest.mark.parametrize("point,committed", [("after_prepared", False), ("before_receipt", True),
                                              ("after_receipt", True)])
def test_reconcile_evidence_after_process_death(tmp_path, point, committed):
    spec = plan()
    store = crash(tmp_path, spec, point)
    assert len(observations(store)) == int(committed)
    state = store.load()
    ref = (state["pending"]["ref"] if "pending" in state else state["summary"]["receipts"]["controls"])
    calls = []

    def finish(mid, step):
        calls.append(step)
        return compute(mid, step)

    report = study.resume(tmp_path, store.mission_id, spec, finish, permissions=GRANT)
    assert calls == ["prices"] and report["steps"] == report["attempts"] == 2
    assert report["status"] == "completed" and report["receipts"]["controls"] == ref
    assert study.resume(tmp_path, store.mission_id, spec, forbidden, permissions=GRANT) == report
    rows = observations(store)
    assert len(rows) == 2
    for step, metadata, payload, key in rows:
        assert payload == PAYLOAD and report["receipts"][step] == key
        assert reference(Record.model_validate_json(metadata), source=payload) == key
    if point == "before_receipt":
        assert store.load()["summary"] == report
        events = [json.loads(e) for e in (store.path / "trace.jsonl").read_text().splitlines()]
        assert [e["recovered"] for e in events if e["kind"] == "receipt"] == [True, False]


@pytest.mark.parametrize("point", ["after_intent", "before_prepared"])
@pytest.mark.parametrize("retry,attempts,status", [(False, 3, "unknown_effect"), (True, 2, "budget_exhausted"),
                                                   (True, 3, "completed")])
def test_only_pure_calculations_may_consume_another_attempt(tmp_path, point, retry, attempts, status):
    spec = plan(repeatable=retry, attempts=attempts)
    store = crash(tmp_path, spec, point)
    assert not observations(store)
    result = study.resume(tmp_path, store.mission_id, spec, compute if retry else forbidden, permissions=GRANT)
    assert result["status"] == status
    assert result["attempts"] == (attempts if retry else 1)
    assert len(observations(store)) == result["steps"] == result["attempts"] - 1
    assert study.resume(tmp_path, store.mission_id, spec, forbidden, permissions=GRANT) == result


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("reason", ["expired", "cancelled", "budget_exhausted"])
def test_reconcile_only_after_authority_ends(tmp_path, monkeypatch, reason, committed):
    now = datetime.now(timezone.utc)
    spec = plan(expires_at=now+timedelta(seconds=45) if reason == "expired" else None)
    store = crash(tmp_path, spec, "before_receipt" if committed else "after_prepared")
    if reason == "cancelled":
        store.cancel()
    else:
        monkeypatch.setattr(study, "time", lambda: now.timestamp()+120)
    result = study.resume(tmp_path, store.mission_id, spec, forbidden, permissions=GRANT)
    assert result["status"] == reason and result["attempts"] == 1
    assert len(observations(store)) == result["steps"] == int(committed)


def test_conflict_stops_without_new_attempt(tmp_path):
    spec = plan()
    store = crash(tmp_path, spec, "after_prepared")
    row = Record.model_validate_json(store.load()["pending"]["record"])
    memory = EvidenceMemory(store.path / "evidence.sqlite3")
    old = memory.record(row, source=b"conflicting payload")
    with pytest.raises(ValueError, match="Conflicting evidence revision"):
        study.resume(tmp_path, store.mission_id, spec, forbidden, permissions=GRANT)
    assert memory.confirmed(old)
    assert store.load()["summary"]["attempts"] == len(observations(store)) == 1


def test_revalidate_authority_budget_source_and_confirmed_evidence(tmp_path):
    spec = plan()
    for scope in ((), ("holdout",), ("research", "paper")):
        with pytest.raises(PermissionError):
            study.create(tmp_path, spec, permissions=scope)
    with pytest.raises(ValueError):
        study.create(tmp_path, spec.model_copy(update={"steps": ("x", "x")}), permissions=GRANT)
    assert not list(tmp_path.iterdir())
    mid = study.create(tmp_path, spec, permissions=GRANT)
    with pytest.raises(PermissionError):
        study.resume(tmp_path, mid, spec, forbidden, permissions=("paper",))
    for changed in (plan(attempts=4), plan(specification_sha256="c"*64), plan(seconds=200.)):
        with pytest.raises(PermissionError):
            study.resume(tmp_path, mid, changed, forbidden, permissions=GRANT)
    report = study.resume(tmp_path, mid, spec, compute, permissions=GRANT, max_steps=1)
    assert report["steps"] == report["attempts"] == 1
    assert report["status"] == "running"
    store = MissionStore(tmp_path, mid)
    with sqlite3.connect(store.path / "evidence.sqlite3") as db:
        altered = b"adjusted"
        db.execute("UPDATE citations SET payload=?,source_sha256=?", (altered, sha256(altered).hexdigest()))
    with pytest.raises(ValueError, match="Evidence receipt mismatch"):
        study.resume(tmp_path, mid, spec, forbidden, permissions=GRANT)


def test_executable_example_resumes_in_separate_process(tmp_path):
    marker = tmp_path / "existing"
    marker.write_bytes(b"preserve")
    path = Path(__file__).resolve().parents[1] / "examples/study_recovery.py"
    command = [sys.executable, "-I", str(path), str(tmp_path)]
    first = json.loads(subprocess.check_output([*command, "--steps", "1"], cwd=tmp_path))
    assert first["status"] == "running"
    final = json.loads(subprocess.check_output([*command, "--resume", first["mission_id"]], cwd=tmp_path))
    assert final["status"] == "completed" and final["attempts"] == 2
    assert final["receipts"]["valuation"] == first["receipts"]["valuation"]
    assert marker.read_bytes() == b"preserve"


def test_retrograde_wall_time_cannot_extend_authority(tmp_path, monkeypatch):
    spec = plan(expires_at=datetime.now(timezone.utc) + timedelta(hours=1))
    mid = study.create(tmp_path, spec, permissions=GRANT)
    start = MissionStore(tmp_path, mid).load()["start"]
    monkeypatch.setattr(study, "time", lambda: start - 10)
    report = study.resume(tmp_path, mid, spec, forbidden, permissions=GRANT)
    assert report["status"] == "budget_exhausted" and not report["attempts"]
