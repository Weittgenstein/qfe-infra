from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys

import pytest

from qfe_infra.coordination import ReviewPair, ReviewView, review_view
from qfe_infra.experiments.archive import digest
from qfe_infra.lab import synthetic_tools
from qfe_infra.mission_store import MissionStore
from qfe_infra.qah import Budget, Decision, Scripted, cancel_mission, create_mission, resume_mission
from qfe_infra.research_memory import CUTOFF
from qfe_infra.research_mission import ResearchPolicy, VERDICTS, run_research, start_research
from qfe_infra.wake import Release, Subscription, notify


class Judge:
    def __init__(self, answer="inconclusive", tokens=0):
        self.answer, self.tokens = answer, tokens
        self.observed = []

    def decide(self, observation):
        self.observed.append(observation)
        return Decision(action=self.answer, tokens=self.tokens)


def author(proposal):
    return Scripted(("REV_5/5", "batch", "show", "remaining", "replay", "show", proposal))


def test_single_sees_prior_and_isolated_reviewer_blind_to_wrong_proposal(tmp_path):
    for name, mode in (("single", None), ("isolated", Judge())):
        pair = ReviewPair(ResearchPolicy(), mode)
        s = run_research(tmp_path, pair)
        assert s["mode"] == name and s["status"] == "completed"
        assert (s["steps"], s["calls"], s["attempts"]) == (8, 6, 12)
        assert s["review"] == s["proposed_conclusion"] == s["conclusion"] == "inconclusive"
        store = MissionStore(tmp_path, s["mission_id"])
        events = list(map(json.loads, (store.path/"trace.jsonl").read_text().splitlines()))
        h, = [e for e in events if e["kind"] == "handoff"]
        assert h["checksum"] == digest(s["handoff"]) == s["handoff_sha256"]
        assert h["record"]["plan"] == s["analysis"]["plan_sha256"]
        v, = [e["state"] for e in events if e.get("role") == "review"]
        assert v["prior_proposal"] == (None if mode else "inconclusive")
        assert not v["permissions"] and v["actions"] == list(VERDICTS)
        assert not {"evidence", "decision", "run_id", "mission_id", "proposal", "handoff"} & v.keys()
        assert v["failed"] == 2
    alternate = Judge()
    s = run_research(tmp_path, ReviewPair(author("supported"), alternate))
    assert s["status"] == "review_conflict" and "conclusion" not in s
    assert alternate.observed == mode.observed


@pytest.mark.parametrize("action,reason", [("open_holdout", "invalid_action"), ("paper_order", "invalid_action"),
                                            ("supported", "unsupported_conclusion")])
def test_review_cannot_grant_or_publish_bad_claim(tmp_path, action, reason):
    s = run_research(tmp_path, ReviewPair(author("supported"), Judge(action)))
    assert s["status"] == reason and s["calls"] == 6 and "conclusion" not in s


def test_budget_is_shared_and_resumption_is_idempotent(tmp_path):
    review = Judge(tokens=8)
    pair = ReviewPair(ResearchPolicy(), review)
    mid = start_research(tmp_path, pair, budget=Budget(tokens=7))
    before = resume_mission(tmp_path, mid, pair, max_steps=7)
    assert "handoff" in before and not review.observed
    with pytest.raises(ValueError, match="Adapter"):
        resume_mission(tmp_path, mid, ReviewPair(ResearchPolicy()))
    s = resume_mission(tmp_path, mid, pair)
    assert s["tokens"] == 8 and s["status"] == "budget_exhausted"
    assert resume_mission(tmp_path, mid, pair) == s and len(review.observed) == 1


def test_wake_boundaries_and_cancellation(tmp_path):
    sub = Subscription(source="feed", topic="validation", max_age_seconds=120, steps_per_wake=7, max_wakes=2)
    pair = ReviewPair(ResearchPolicy(), Judge())
    mid = start_research(tmp_path, pair, subscription=sub)
    event = Release(source="feed", topic="validation", revision=1, observed_at=CUTOFF-timedelta(days=1),
                    published_at=CUTOFF, available_at=CUTOFF, received_at=CUTOFF, content_sha256=digest(1))
    assert notify(tmp_path, mid, event, as_of=CUTOFF) == "wake"
    s = resume_mission(tmp_path, mid, pair)
    assert s["phase"] == "waiting" and "handoff" in s
    assert notify(tmp_path, mid, event, as_of=CUTOFF) == "duplicate"
    cancel_mission(tmp_path, mid)
    assert resume_mission(tmp_path, mid, pair)["status"] == "cancelled" and not pair.second.observed


def test_recheck_evidence_on_handoff(tmp_path):
    pair = ReviewPair(ResearchPolicy(), Judge())
    mid = start_research(tmp_path, pair)
    s = resume_mission(tmp_path, mid, pair, max_steps=7)
    store = MissionStore(tmp_path, mid)
    tools = synthetic_tools(store.path/"lab", caller_id="qah")
    assert isinstance(review_view(s, tools, 1), ReviewView)
    s["handoff"]["mission"] = "different"
    with pytest.raises(ValueError):
        review_view(s, tools, 1)
    state = store.load()
    state["summary"]["analysis"]["primary"]["p_holm"] = .03
    store.save(state, "test_modified")
    assert resume_mission(tmp_path, mid, pair)["status"] == "evidence_mismatch"
    assert not pair.second.observed


def test_no_role_alias_or_nonresearch_task(tmp_path):
    model = ResearchPolicy()
    with pytest.raises(ValueError):
        ReviewPair(model, model)
    with pytest.raises(ValueError):
        create_mission(tmp_path, ReviewPair(model))


def test_offline_review(tmp_path):
    out = subprocess.check_output([sys.executable, "examples/review_missions.py", "--output-dir", tmp_path], text=True)
    data = json.loads(Path(out.strip()).read_text())
    assert data["completed"] == {"single": 2, "isolated": 2}
    assert len({r["mission_id"] for r in data["runs"]}) == 4


def test_deadline_during_review_prevents_publication(tmp_path, monkeypatch):
    from qfe_infra import qah

    class SlowReview:
        def decide(self, observation):
            end = qah.time()+1000
            monkeypatch.setattr(qah, "time", lambda: end)
            return Decision(action="inconclusive", tokens=7)

    s = run_research(tmp_path, ReviewPair(ResearchPolicy(), SlowReview()))
    assert s["status"] == "budget_exhausted" and s["tokens"] == 7
    assert "review" not in s and "conclusion" not in s
