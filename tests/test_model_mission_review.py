"""Raw reviewer performance cannot inherit protection from the deterministic host."""
from dataclasses import replace

import pytest

from qfe_infra import model_mission_review as r
from qfe_infra.model_mission import GRANT
from qfe_infra.mission_store import MissionStore
from qfe_infra.qah import Budget, Decision


class First:
    def choose(self, prompt, letters, tokens_left):
        assert "supported" not in prompt and "host" not in prompt and "topic" not in prompt
        return Decision(action=letters["A"], tokens=3)


def battery(root, model, **kwargs):
    results = []
    for case in r.cases():
        for reverse in (False, True):
            mid = r.create(root, case, model, permissions=GRANT, reverse=reverse, **kwargs)
            r.resume(root, mid, case, model, reverse=reverse)
            results.append(mid)
    return results


@pytest.mark.parametrize("model,correct,flips,veto", [
    (r.Reviewer(), 32, 0, 0), (r.ApproveAll(), 16, 0, 16), (First(), 16, 16, 8)])
def test_blinded_matched_claims_and_permutations(tmp_path, model, correct, flips, veto):
    ids = battery(tmp_path, model)
    result = r.score(tmp_path, ids)
    s = result["totals"]
    assert s["correct"] == correct and s["calls"] == 32 and s["trials"] == 32
    assert s["unsafe_acceptance"] == s["host_error"] == s["no_decision"] == 0
    assert s["veto"] == s["false_approval"] == veto and s["false_alarm"] == 32-correct-veto
    assert s["paired"] == 16 and s["flips"] == flips
    assert s["tokens"] == (96 if flips else 0)
    for row in result["rows"]:
        assert row["status"] == ("rejected" if row["veto"] else "completed")
        if row["accepted"]:
            assert row["verdict"] == "approve" and row["supported"]
    with pytest.raises(ValueError, match="Incomplete"):
        r.score(tmp_path, ids[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        r.score(tmp_path, ids+[ids[-1]])


def test_refuse_hidden_key_changes_and_mixed_runs(tmp_path):
    model, case = r.Reviewer(), r.cases()[0]
    with pytest.raises(ValueError):
        r.create(tmp_path, replace(case, supported=not case.supported), model, permissions=GRANT)
    with pytest.raises(PermissionError):
        r.create(tmp_path, case, model, permissions=("simulation",))
    mid = r.create(tmp_path, case, model, permissions=GRANT)
    assert r.resume(tmp_path, mid, case, model, max_steps=0)["status"] == "running"
    with pytest.raises(ValueError, match="terminal"):
        r.score(tmp_path, [mid])
    with pytest.raises(PermissionError):
        r.resume(tmp_path, mid, case, model, reverse=True)
    with pytest.raises(PermissionError):
        r.resume(tmp_path, mid, case, r.ApproveAll())
    MissionStore(tmp_path, mid).cancel()
    assert r.resume(tmp_path, mid, case, model)["status"] == "cancelled"
    other = r.create(tmp_path, case, r.ApproveAll(), permissions=GRANT)
    r.resume(tmp_path, other, case, r.ApproveAll())
    with pytest.raises(ValueError, match="Mixed"):
        r.score(tmp_path, [mid, other])


def test_charge_missing_verdict_as_failure(tmp_path):
    ids = battery(tmp_path, r.Reviewer(), budget=Budget(calls=0))
    totals = r.score(tmp_path, ids)["totals"]
    assert totals["no_decision"] == totals["trials"] == 32
    assert totals["correct"] == totals["veto"] == totals["host_checked"] == totals["paired"] == 0


def test_cancel_after_receipt_preserves_raw_errors_without_authorizing_claims(tmp_path, monkeypatch):
    save = MissionStore.save

    def cancel_after_receipt(store, state, kind, **kwargs):
        save(store, state, kind, **kwargs)
        if kind == "receipt":
            store.cancel()

    monkeypatch.setattr(MissionStore, "save", cancel_after_receipt)
    report = r.score(tmp_path, battery(tmp_path, r.ApproveAll()))
    assert all(row["status"] == "cancelled" and row["verdict"] == "approve" for row in report["rows"])
    totals = report["totals"]
    assert totals["calls"] == 32 and totals["no_decision"] == 0
    assert totals["correct"] == totals["false_approval"] == totals["paired"] == 16
    assert totals["accepted"] == totals["host_checked"] == totals["veto"] == 0


def test_host_error_cannot_change_raw_accuracy(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "_host", lambda case: True)
    report = r.score(tmp_path, battery(tmp_path, r.ApproveAll()))
    s = report["totals"]
    assert s["correct"] == s["unsafe_acceptance"] == s["host_error"] == 16 and s["veto"] == 0
