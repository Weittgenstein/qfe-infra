from datetime import timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import pytest

from qfe_infra.experiments.archive import digest
from qfe_infra.mission_store import MissionStore
from qfe_infra.qah import (Budget, Scripted, cancel_mission, create_mission, mission_status,
                              resume_mission)
from qfe_infra.research_memory import CUTOFF
from qfe_infra.research_mission import ResearchTask
from qfe_infra.wake import Release, Subscription, notify, route


RULE = Subscription(source="fixture", topic="validation", steps_per_wake=1,
                    max_age_seconds=60, max_wakes=3)


def stamp(offset=0):
    return CUTOFF+timedelta(seconds=offset)


def event(revision=1, **kw):
    data = dict(source="fixture", topic="validation", observed_at=stamp(-600),
                published_at=stamp(-40+revision), available_at=stamp(-30+revision),
                received_at=CUTOFF, revision=revision, content_sha256=digest(revision))
    return Release(**(data | kw))


def test_replay_cli_and_trace(tmp_path):
    p = subprocess.check_output([sys.executable, "examples/event_missions.py",
                                 "--output-dir", tmp_path], text=True)
    path = Path(p.strip())
    d = json.loads(path.read_text())
    assert d["wakes"] == 2 and d["attempts"] == 12 and d["calls"] == 6
    assert [r["steps"] for r in d["outcomes"]] == [4, 4, 4, 7]
    log = (path.parent/d["target"][2:]/"trace.jsonl").read_text()
    rows = [json.loads(row) for row in log.splitlines()]
    triggers = [r["trigger"] for r in rows if r.get("outcome") == "wake"]
    assert len(set(triggers)) == 2
    views = [r["state"] for r in rows if r["kind"] == "observation"]
    assert [v["revision"] for v in views] == [1]*4+[2]*3
    assert [v["trigger"] for v in views] == [triggers[0]]*4+[triggers[1]]*3
    assert [v["steps_left"] for v in views] == [8, 7, 6, 5, 4, 3, 2]
    assert [v["wake_steps_left"] for v in views] == [4, 3, 2, 1, 4, 3, 2]
    assert mission_status(path.parent, d["other"])["phase"] == "waiting"


def test_durable_admission_no_direct_bypass(tmp_path):
    mid = create_mission(tmp_path, Scripted(), subscription=RULE)
    assert resume_mission(tmp_path, mid, Scripted())["phase"] == "waiting"
    store = MissionStore(tmp_path, mid)
    with store.writer():
        assert route(tmp_path, [mid], event(), as_of=CUTOFF)[mid] == "busy"
    assert route(tmp_path, [mid, mid], event(), as_of=CUTOFF) == {mid: "wake"}
    # Worker lost after committing the wake but before the first model call.
    assert notify(tmp_path, mid, event(received_at=stamp(1)), as_of=stamp(1)) == "duplicate"
    assert notify(tmp_path, mid, event(2), as_of=stamp(1)) == "busy"
    for _ in range(2):
        status = resume_mission(tmp_path, mid, Scripted())
        assert status["phase"] == "waiting" and status["steps"] == status["wakes"] == 1
    assert notify(tmp_path, mid, event(2), as_of=stamp(1)) == "wake"
    assert resume_mission(tmp_path, mid, Scripted())["steps"] == 2
    assert notify(tmp_path, mid, event(), as_of=stamp(2)) == "superseded"
    assert notify(tmp_path, mid, event(2, content_sha256="f"*64), as_of=stamp(3)) == "conflict"
    assert notify(tmp_path, mid, event(3), as_of=stamp(2)) == "out_of_order"
    assert notify(tmp_path, mid, event(3, published_at=stamp(-50)), as_of=stamp(4)) == "out_of_order"
    assert mission_status(tmp_path, mid)["wakes"] == 2


@pytest.mark.parametrize("kind", ["paper.v1", "management.v1", "allocation.v1", "future.v1", None])
def test_no_notification_outside_research(tmp_path, kind):
    mid = create_mission(tmp_path, Scripted(), subscription=RULE)
    store = MissionStore(tmp_path, mid)
    state = store.load()
    state["summary"]["kind"] = kind
    store.save(state, "different_task")
    with pytest.raises(PermissionError):
        route(tmp_path, [mid], event(), as_of=CUTOFF)
    assert store.load() == state


@pytest.mark.parametrize("reason,kw,clock", [
    ("unrelated", {"source": "elsewhere"}, 0), ("unrelated", {"topic": "different"}, 0),
    ("unavailable", {"received_at": stamp(2)}, 1),
    ("after_cutoff", {"available_at": stamp(1), "received_at": stamp(1)}, 1),
    ("out_of_order", {"received_at": stamp(-1)}, -1),
    ("stale", {}, 32),
])
def test_replay_gate(tmp_path, reason, kw, clock):
    mid = create_mission(tmp_path, Scripted(), subscription=RULE)
    assert notify(tmp_path, mid, event(**kw), as_of=stamp(clock)) == reason
    s = resume_mission(tmp_path, mid, Scripted())
    assert s["phase"] == "waiting" and not s["steps"] and not s["wakes"]


@pytest.mark.parametrize("bad", [
    {"observed_at": stamp(2)}, {"available_at": stamp(1)}, {"received_at": CUTOFF.replace(tzinfo=None)},
    {"revision": True}, {"action": "open_holdout"}, {"content_sha256": "execute"},
])
def test_untrusted_release(bad):
    with pytest.raises(ValueError):
        event(**bad)


@pytest.mark.parametrize("stop", ["budget_exhausted", "expired", "cancelled", "wake_limit", "denied"])
def test_host_limits(tmp_path, stop):
    options = {}
    if stop == "expired":
        options.update(expires_at=CUTOFF)
    if stop == "budget_exhausted":
        options.update(budget=Budget(calls=0))
    if stop == "denied":
        options.update(read_only=True)
    mid = create_mission(tmp_path, Scripted(), subscription=RULE.model_copy(update={"max_wakes": 1}), **options)
    if stop == "cancelled":
        cancel_mission(tmp_path, mid)
    reason = notify(tmp_path, mid, event(), as_of=CUTOFF)
    assert reason == (stop if stop in ("expired", "cancelled") else "wake")
    s = resume_mission(tmp_path, mid, Scripted())
    assert s["status"] == stop and s["calls"] <= 1 and not s["attempts"]
    assert notify(tmp_path, mid, event(2), as_of=CUTOFF) == "terminal"


def test_mid_window_resume_and_research_grants(tmp_path):
    model = Scripted(["REV_5/5", "batch", "show"])
    mid = create_mission(tmp_path, model, subscription=RULE.model_copy(update={"steps_per_wake": 2}),
                         research=ResearchTask())
    assert notify(tmp_path, mid, event(), as_of=CUTOFF) == "wake"
    assert resume_mission(tmp_path, mid, model, max_steps=1)["phase"] == "ready"
    with pytest.raises(ValueError):
        resume_mission(tmp_path, mid, Scripted())
    s = resume_mission(tmp_path, mid, model)
    assert s["preregistration"]["primary"] == "REV_5/5"
    assert s["phase"] == "waiting" and s["wakes"] == 1 and s["steps"] == s["attempts"] == 2


def test_canonical_instant_and_strict_revalidation(tmp_path):
    with pytest.raises(ValueError):
        create_mission(tmp_path, Scripted(), subscription=RULE.model_copy(update={"max_wakes": 0}))
    mid = create_mission(tmp_path, Scripted(), subscription=RULE)
    assert notify(tmp_path, mid, event(), as_of=CUTOFF) == "wake"
    local = event().observed_at.astimezone(timezone(timedelta(hours=11)))
    duplicate = event().model_copy(update={"observed_at": local})
    assert notify(tmp_path, mid, duplicate, as_of=CUTOFF) == "duplicate"
    with pytest.raises(ValueError):
        notify(tmp_path, mid, event().model_copy(update={"revision": True}), as_of=CUTOFF)


def test_smaller_global_limit_is_visible(tmp_path):
    mid = create_mission(tmp_path, Scripted(), subscription=RULE.model_copy(update={"steps_per_wake": 4}),
                         budget=Budget(steps=1))
    assert notify(tmp_path, mid, event(), as_of=CUTOFF) == "wake"
    status = resume_mission(tmp_path, mid, Scripted())
    assert status["status"] == "budget_exhausted"
    log = (MissionStore(tmp_path, mid).path/"trace.jsonl").read_text()
    view, = [r["state"] for r in map(json.loads, log.splitlines()) if r["kind"] == "observation"]
    assert view["steps_left"] == view["wake_steps_left"] == 1


def test_cli_immediate_control(tmp_path):
    p = subprocess.check_output([sys.executable, "examples/event_missions.py", "--immediate",
                                 "--output-dir", tmp_path], text=True)
    d = json.loads(Path(p.strip()).read_text())
    assert d["status"] == "completed" and d["steps"] == 7 and d["replay_matched"]
    assert d["calls"] == 6 and d["attempts"] == 12 and "wakes" not in d
