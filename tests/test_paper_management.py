from datetime import datetime, timedelta, timezone

import pytest

from qfe_infra import qah
from qfe_infra.mission_store import MissionStore
from qfe_infra.paper.account import Account, Conflict
from qfe_infra.paper.market import Action, Tick, USD
from qfe_infra.paper_management import Normal, Rule, reconcile, review, start, verify
from qfe_infra.qah import Budget, Decision

BUDGET = Budget(steps=8, tokens=2048, calls=0, attempts=0)
FIRST = datetime(2023, 3, 1, 14, tzinfo=timezone.utc)


def setup_job(root, *, model=None, budget=BUDGET, order_limit=42000):
    a = Account.create(root, "drill", clock="replay")
    a.supervise(86400, as_of=FIRST)
    m = a.authorize("primary", expires_at=FIRST+timedelta(days=5),
                    max_order_atoms=order_limit*USD, paper_orders=True)
    mid = start(root, a, model or Rule(), mandate=m, symbol="AAA", budget=budget, paper_orders=True)
    return a, m, mid


def mark(a, seq, price=100, **kwargs):
    day = FIRST+timedelta(days=(seq-1)//2)
    if seq % 2:
        a.supervise(86400, as_of=day)
    now = day+timedelta(hours=0 if seq % 2 else 6)
    return a.advance(Tick(seq=seq, kind="open" if seq % 2 else "close",
                          prices=(("AAA", price*USD),), at=now, received_at=now, **kwargs))


def pair(a, day=1, close=100):
    mark(a, 2*day-1)
    mark(a, 2*day, close)


def finish(root, a, *mids):
    a.stop()
    return verify(root, mids, paper_account="drill", expected_checksum=a.verify())


def test_research_mission_controls_cannot_inspect_or_cancel_management(tmp_path):
    a, m, mid = setup_job(tmp_path)
    store = MissionStore(tmp_path, mid)
    before = store.load()
    for operation in (qah.mission_status, qah.cancel_mission):
        with pytest.raises(PermissionError):
            operation(tmp_path, mid)
    with pytest.raises(PermissionError):
        qah.resume_mission(tmp_path, mid, qah.Scripted())
    assert not store.cancelled() and store.load() == before
    pair(a)
    assert review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)["outcome"] == "submitted"


def test_explicit_scoped_authority_and_policy(tmp_path):
    a, m, mid = setup_job(tmp_path)
    with pytest.raises(FileExistsError):
        start(tmp_path, a, Rule(), mandate=m, symbol="AAA", budget=BUDGET, paper_orders=True)
    for kwargs in (dict(paper_orders=1), dict(paper_orders=True, budget=Budget())):
        params = dict(budget=BUDGET)
        params.update(kwargs)
        with pytest.raises(PermissionError):
            start(tmp_path, a, Rule(), mandate=m, symbol="AAA", **params)
    pair(a)
    for model, mandate, permission in ((Rule(), m, False), (Normal(), m, True),
                                       (Rule(), m.model_copy(update=dict(max_orders=1000)), True)):
        with pytest.raises(PermissionError):
            review(tmp_path, mid, a, model, mandate=mandate, paper_orders=permission)
    assert not a.status().working and MissionStore(tmp_path, mid).load()["summary"]["steps"] == 0


def test_recover_committed_without_second_inference_then_renew_and_handover(tmp_path):
    a, m, mid = setup_job(tmp_path)
    pair(a)
    pending = review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True, defer_confirmation=True)
    assert pending["outcome"] == "pending"
    # Recovery remains possible after a fill and authority rotation.
    m2 = a.renew(m, expires_at=FIRST+timedelta(days=10), paper_orders=True)
    pair(a, 2, 95)
    a = Account(tmp_path, "drill")
    with pytest.raises(Conflict, match="Unresolved"):
        review(tmp_path, mid, a, Rule(), mandate=m2, paper_orders=True)
    assert reconcile(tmp_path, mid, a)["outcome"] == "recovered"
    with pytest.raises(Conflict):
        reconcile(tmp_path, mid, a)
    with pytest.raises(PermissionError):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    r = review(tmp_path, mid, a, Rule(), mandate=m2, paper_orders=True)
    assert r["view"]["drawdown_bps"] == 500 and r["signed"] == -147
    a.revoke(m2)
    new = a.authorize("primary", expires_at=FIRST+timedelta(days=10), paper_orders=True)
    other = start(tmp_path, a, Rule(), mandate=new, symbol="AAA", budget=BUDGET, paper_orders=True)
    pair(a, 3)
    with pytest.raises(PermissionError):
        review(tmp_path, mid, a, Rule(), mandate=new, paper_orders=True)
    review(tmp_path, other, a, Rule(), mandate=new, paper_orders=True)
    report = finish(tmp_path, a, mid, other)
    assert report["correct"] == report["steps"] == 3 and report["drift"] == 1
    assert report["audit"]["fills"] == 1 and report["audit"]["cancellation_reasons"]["revoked"] == 1
    with pytest.raises(Conflict):
        finish(tmp_path, a, other)


def test_split_adjustment_and_exact_veto(tmp_path):
    a, m, mid = setup_job(tmp_path, model=Normal())
    pair(a)
    review(tmp_path, mid, a, Normal(), mandate=m, paper_orders=True)
    mark(a, 3, 50, actions=(Action(symbol="AAA", numerator=2),))
    mark(a, 4, 49)
    record = review(tmp_path, mid, a, Normal(), mandate=m, paper_orders=True)
    assert record["view"]["drawdown_bps"] == 200
    mark(a, 5, 49)
    mark(a, 6, 47)
    assert review(tmp_path, mid, a, Normal(), mandate=m, paper_orders=True)["outcome"] == "veto"
    with pytest.raises(Conflict):
        review(tmp_path, mid, a, Normal(), mandate=m, paper_orders=True)
    assert not a.status().working
    result = finish(tmp_path, a, mid)
    assert result["correct"] == 2 and result["audit"]["orders"] == 2


def test_revocation_during_inference_prevents_commit(tmp_path, monkeypatch):
    a, m, mid = setup_job(tmp_path)
    pair(a)

    def withdraw(self, view):
        Account(tmp_path, "drill").revoke(m)
        return Decision(action="normal", tokens=3)

    monkeypatch.setattr(Rule, "decide", withdraw)
    result = review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    assert result["outcome"] == "not_applied"
    report = finish(tmp_path, a, mid)
    assert report["tokens"] == 3 and report["audit"]["orders"] == 0


def test_no_model_retry_on_unknown_inference(tmp_path, monkeypatch):
    a, m, mid = setup_job(tmp_path)
    pair(a)
    calls = []

    def fail(self, view):
        calls.append(view)
        raise RuntimeError

    monkeypatch.setattr(Rule, "decide", fail)
    with pytest.raises(RuntimeError):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    with pytest.raises(Conflict):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    with pytest.raises(Conflict):
        finish(tmp_path, a, mid)
    assert len(calls) == 1 and not MissionStore(tmp_path, mid).load()["summary"]["tokens_complete"]


def test_invalid_reply_keeps_known_usage_without_retry_or_submission(tmp_path, monkeypatch):
    account, mandate, mid = setup_job(tmp_path)
    pair(account)
    calls = []

    def malformed(self, view):
        calls.append(view)
        return dict(action=None, tokens=7, detail="private data")

    monkeypatch.setattr(Rule, "decide", malformed)
    with pytest.raises(ValueError):
        review(tmp_path, mid, account, Rule(), mandate=mandate, paper_orders=True)
    with pytest.raises(Conflict, match="Unresolved"):
        review(tmp_path, mid, account, Rule(), mandate=mandate, paper_orders=True)
    with pytest.raises(Conflict, match="No recoverable"):
        reconcile(tmp_path, mid, account)
    events = []
    worker = MissionStore(tmp_path, mid).load(events=events)
    assert len(calls) == 1 and not account.status().working
    assert worker["summary"]["tokens"] == 7
    assert "private data" not in str((events, worker))
    with pytest.raises(Conflict):
        finish(tmp_path, account, mid)


@pytest.mark.parametrize("cancel", [True, False])
def test_budget_or_cancel_after_decision_preserves_cost_prevents_effect(tmp_path, monkeypatch, cancel):
    a, m, mid = setup_job(tmp_path)
    pair(a)
    store = MissionStore(tmp_path, mid)

    def late(self, view):
        if cancel:
            store.cancel()
        return Decision(action="normal", tokens=2 if cancel else BUDGET.tokens+1)

    monkeypatch.setattr(Rule, "decide", late)
    with pytest.raises(PermissionError):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    assert not a.status().working and store.load()["summary"]["tokens"] > 0
    with pytest.raises(Conflict):
        finish(tmp_path, a, mid)


def test_policy_cannot_override_independent_notional_limit(tmp_path):
    a, m, mid = setup_job(tmp_path, order_limit=100)
    pair(a)
    assert review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)["outcome"] == "not_applied"
    assert finish(tmp_path, a, mid)["audit"]["orders"] == 0


def test_account_audit_alone_cannot_certify_worker(tmp_path):
    a, m, mid = setup_job(tmp_path)
    pair(a)
    a.submit(m, 2, {"AAA": 250})
    with pytest.raises(Conflict, match="unattributed"):
        finish(tmp_path, a, mid)


def test_cannot_duplicate_worker_by_changing_store(tmp_path):
    a, m, mid = setup_job(tmp_path)
    other = tmp_path/"parallel"
    with pytest.raises(PermissionError, match="directory"):
        start(other, a, Normal(), mandate=m, symbol="AAA", budget=BUDGET, paper_orders=True)
    with pytest.raises(PermissionError, match="directory"):
        review(other, mid, a, Rule(), mandate=m, paper_orders=True)
    with pytest.raises(PermissionError, match="directory"):
        reconcile(other, mid, a)
    assert not other.exists()


def test_handover_needs_new_observation_even_after_hold(tmp_path, monkeypatch):
    a, m, mid = setup_job(tmp_path)
    pair(a)
    monkeypatch.setattr(Rule, "decide", lambda self, view: Decision(action="hold", tokens=2))
    assert review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)["outcome"] == "hold"
    a.revoke(m)
    new = a.authorize("primary", expires_at=FIRST+timedelta(days=2), paper_orders=True)
    next_id = start(tmp_path, a, Rule(), mandate=new, symbol="AAA", budget=BUDGET, paper_orders=True)
    with pytest.raises(Conflict, match="new close"):
        review(tmp_path, next_id, a, Rule(), mandate=new, paper_orders=True)
    pair(a, 2)
    review(tmp_path, next_id, a, Rule(), mandate=new, paper_orders=True)
    assert finish(tmp_path, a, mid, next_id)["tokens"] == 4


def test_matched_manual_order_is_not_a_recoverable_receipt(tmp_path, monkeypatch):
    a, m, mid = setup_job(tmp_path)
    pair(a)

    def manual(self, view):
        Account(tmp_path, "drill").submit(m, 2, {"AAA": 250})
        return Decision(action="normal", tokens=1)

    monkeypatch.setattr(Rule, "decide", manual)
    with pytest.raises(Conflict, match="different order"):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    assert len(a.status().working) == 1
    with pytest.raises(Conflict, match="different order"):
        reconcile(tmp_path, mid, a)
    with pytest.raises(Conflict):
        finish(tmp_path, a, mid)


def test_checkpoint_alone_cannot_hide_missed_review_or_change_budget(tmp_path):
    a, m, mid = setup_job(tmp_path)
    pair(a)
    review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    pair(a, 2)
    store = MissionStore(tmp_path, mid)
    worker = store.load()
    worker["summary"]["budget"]["steps"] += 1
    store.save(worker, "rewrite")
    with pytest.raises(Conflict, match="worker trace"):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    with pytest.raises(Conflict, match="worker trace"):
        finish(tmp_path, a, mid)


def test_unknown_submission_before_commit_does_not_retry(tmp_path, monkeypatch):
    a, m, mid = setup_job(tmp_path)
    pair(a)

    def unavailable(*args, **kwargs):
        raise ConnectionError

    monkeypatch.setattr(a, "submit", unavailable)
    with pytest.raises(ConnectionError):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    assert reconcile(tmp_path, mid, a)["outcome"] == "not_applied"
    with pytest.raises(Conflict):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    assert finish(tmp_path, a, mid)["audit"]["orders"] == 0


def test_close_and_step_limits_checked_before_inference(tmp_path):
    a, m, mid = setup_job(tmp_path, budget=Budget(steps=1, calls=0, attempts=0))
    pair(a)
    a.heartbeat(as_of=a.status().watermark+timedelta(seconds=61))
    with pytest.raises(Conflict, match="stale"):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    pair(a, 2)
    review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    pair(a, 3)
    with pytest.raises(PermissionError, match="budget"):
        review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)
    assert finish(tmp_path, a, mid)["steps"] == 1


def test_cancel_at_final_boundary_fences_submit(tmp_path, monkeypatch):
    a, m, mid = setup_job(tmp_path)
    pair(a)
    guard = MissionStore.effect_guard

    def cancel_before_lock(store):
        store.cancel()
        return guard(store)

    monkeypatch.setattr(MissionStore, "effect_guard", cancel_before_lock)
    assert review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)["outcome"] == "not_applied"
    assert not a.status().working and finish(tmp_path, a, mid)["audit"]["orders"] == 0


def test_committing_order_serializes_with_mission_cancel(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3

    a, m, mid = setup_job(tmp_path)
    pair(a)
    store = MissionStore(tmp_path, mid)
    original = a.submit

    def during(*args, **kwargs):
        with closing(sqlite3.connect(store.database, timeout=0)) as db:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                db.execute("BEGIN IMMEDIATE")
        return original(*args, **kwargs)

    monkeypatch.setattr(a, "submit", during)
    assert review(tmp_path, mid, a, Rule(), mandate=m, paper_orders=True)["outcome"] == "submitted"
    store.cancel()
    assert store.cancelled() and len(a.status().working) == 1
    # The separate account stop is needed to cancel already committed working orders.
    assert finish(tmp_path, a, mid)["audit"]["cancellation_reasons"] == {"halted": 1}
