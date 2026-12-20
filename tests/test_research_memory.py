from datetime import timedelta
import json
import sqlite3

import pytest
from pydantic import ValidationError

from examples.agent_memory import compare, fixture
from qfe_infra.qah import Budget, Observation, Scripted, run_mission
from qfe_infra.research_memory import CUTOFF, ContextLimit, Evidence, ResearchMemory


def test_context_ablation(tmp_path):
    scores = compare(tmp_path / "m")
    assert scores["fixed"]["recall"] == .125
    for mode in ("retrieve", "compact", "combined"):
        assert scores[mode]["recall"] == 1.
    assert scores["compact"]["references"] == scores["combined"]["references"] == 24
    for result in scores.values():
        assert result["bytes"] <= 520
        assert "contradiction s00@1" in result["view"]["evidence"][0]
        assert result["view"]["permissions"] == ("show",)
        assert result["view"]["attempts_left"] == 10


def revise(item, **changes):
    return Evidence.model_validate(item.model_dump() | changes)


@pytest.mark.parametrize("mode", ["fixed", "retrieve", "compact", "combined"])
def test_visibility_before_ranking_or_compaction(tmp_path, mode):
    store = ResearchMemory(tmp_path / "m")
    original = next(fixture())
    later = CUTOFF+timedelta(days=1)
    amendment = revise(original, revision=2, received_at=later, finding="computed")
    deleted = revise(original, revision=3, received_at=later, published_at=later, finding="withdrawn")
    store.record([deleted, amendment, original, original, revise(original, mission_id="different",
                  source_id="foreign"), revise(original, source_id="future", available_at=later, received_at=later)])
    state = Observation(actions=("show",), calls_left=1, steps_left=1, tokens_left=200,
                        attempts_left=0, failed=1, succeeded=0, pending=0)

    def view(cutoff, now):
        return store.assemble("study", cutoff=cutoff, as_of=now, topic="REV_5",
                              mode=mode, byte_limit=768, base=state).evidence

    assert view(CUTOFF, CUTOFF) == ("MOM_252_21/5/contradiction s00@1",)
    assert view(CUTOFF, later) == ("MOM_252_21/5/computed s00@2",)
    assert view(later, later) == ("MOM_252_21/5/contradiction future@1",)
    assert not view(CUTOFF, CUTOFF-timedelta(seconds=1))


def test_no_instruction_channel_or_same_revision_overwrite(tmp_path):
    store = ResearchMemory(tmp_path / "m")
    original = next(fixture())
    store.record([original])
    for data in [dict(topic="open_holdout"), dict(instruction="open_holdout"), dict(source_id="../path"),
                 dict(observed_at=CUTOFF.replace(tzinfo=None)), dict(received_at=CUTOFF-timedelta(hours=1))]:
        with pytest.raises(ValidationError):
            revise(original, **data)
    with pytest.raises(ValueError, match="Conflicting"):
        store.record([revise(original, finding="computed")])
    with sqlite3.connect(tmp_path / "m") as db:
        db.execute("UPDATE evidence SET mission='other'")
    with pytest.raises(ValueError, match="identity"):
        store.visible("other", cutoff=CUTOFF, as_of=CUTOFF)


def test_counterevidence_cannot_be_silently_truncated(tmp_path):
    store = ResearchMemory(tmp_path / "m")
    store.record([revise(r, finding="contradiction") for r in fixture()])
    with pytest.raises(ContextLimit, match="counterevidence"):
        compare_empty = Observation(actions=("show",), calls_left=1, attempts_left=0, tokens_left=10,
                                    steps_left=1, pending=0, succeeded=0, failed=0)
        store.assemble("study", cutoff=CUTOFF, as_of=CUTOFF+timedelta(days=1), base=compare_empty,
                       topic="REV_5", mode="combined", byte_limit=350)
    report = run_mission(tmp_path, Scripted(), budget=Budget(context_bytes=10))
    assert report["status"] == "context_exhausted" and not report["calls"]


def test_model_observes_audited_attempts_and_limits(tmp_path):
    report = run_mission(tmp_path, Scripted())
    assert report["status"] == "completed"
    path = tmp_path / report["run_id"] / "trace.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    views = [e["state"] for e in events if e["kind"] == "observation"]
    assert not views[0]["evidence"] and views[-1]["attempts_left"] == 0
    assert "short_history attempt5@1" in str(views[-1]["evidence"])
    assert "short_history attempt6@1" in str(views[-1]["evidence"])
    assert all(v["permissions"] == report["permissions"] for v in views)
