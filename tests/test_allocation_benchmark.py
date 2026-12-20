import json

import pytest

from qfe_infra import allocation_benchmark as ab
from qfe_infra.experiments.archive import digest
from qfe_infra.portfolio_mission import Constant, Intent


def test_pinned_tasks_and_balanced_boundary_cases(monkeypatch):
    tasks = ab.protocol()
    assert digest(tasks) == "00e8fadb5ac4af11e80410a7d08b5af6571b1c8c660de0589a0dc5b276f5fb79"
    assert tasks["budget"]["calls"] == tasks["budget"]["attempts"] == 0
    probes = [ab._probe(v) for v in tasks["probes"]]
    monkeypatch.setattr(ab, "threshold", lambda vol: "reduce")
    rows = [ab._minimal(ab._Rule(), probe=p)["decisions"][0] for p in probes]
    assert [d["matched"] for d in rows] == [False]*3+[True]*3
    assert len({r["prompt_sha256"] for r in rows}) == 6
    assert all(not p.permissions for p in probes)


def test_freeze_before_calls_pair_and_reconcile(tmp_path, monkeypatch):
    monkeypatch.setattr(ab, "SEEDS", (21401,))
    propose = ab._Rule.propose

    def checked(self, view):
        manifest, = tmp_path.glob("*/manifest.json")
        assert json.loads(manifest.read_text())["protocol_sha256"] == digest(ab.protocol())
        return propose(self, view)

    monkeypatch.setattr(ab._Rule, "propose", checked)
    path = ab.benchmark(tmp_path, paper_account="exercise", paper_orders=True, models=[tmp_path/"missing"])
    result = json.loads(path.read_text())
    assert result["manifest_sha256"] == digest(json.loads((path.parent/"manifest.json").read_text()))
    assert result["unavailable"] == [dict(model="unavailable-0", reason="missing")]
    rule = result["cases"]["rule"]
    assert rule["matched_pairs"] == rule["pairs"] == 2
    assert rule["summary"]["probes"]["matches"] == 6
    for name, count in (("LLM10", 13), ("LLM11", 3)):
        pair = rule["summary"][name]
        assert pair["minimal"]["matches"] == pair["qah"]["matches"] == count
        assert pair["minimal"]["recovery_attempts"] == 0
        assert pair["qah"]["recoveries"] == pair["qah"]["successes"] == 1
    paper = rule["trials"][-1]
    assert paper["duplicates"] == 22 and paper["orders"] > paper["cancelled"] > 0


def test_rejected_plans_cannot_earn_fault_recovery(tmp_path):
    r = ab._qah(tmp_path, Constant("expand"), 21401, "LLM11", ab.Grant(account="p", clock="replay"))
    assert r["status"] == "completed" and r["recovery"] is None
    assert r["orders"] == 0 and not ab._finish(r, 3)["success"]
    assert [d["rejection"] for d in r["decisions"]] == ["gross_limit"]*3


@pytest.mark.parametrize("alter,reason,known", [
    (dict(tokens=4097), "budget_exhausted", True), (dict(tokens=True), "invalid_intent", False),
    (dict(as_of="tomorrow"), "stale_intent", True), (dict(rule="transfer"), "invalid_intent", True)])
def test_same_contract_in_both_loops(tmp_path, alter, reason, known):
    class Bad:
        configuration_sha256 = digest(alter)

        def propose(self, view):
            data = Intent(request=view.request, as_of=view.as_of, tokens=2, rule="reduce").model_dump()
            return dict(data, **alter)

    for row in (ab._minimal(Bad(), 21401, 72), ab._qah(tmp_path, Bad(), 21401, "LLM10", None)):
        assert row["status"] == reason and row["tokens_complete"] is known
        assert not row["decisions"] and not ab._finish(row, 13)["success"]
        summary = ab._summary([dict(row, seed=21401)], 13)
        assert summary["scheduled"] == 13 and summary["decisions"] == 0
        assert summary["tokens_per_success"] is summary["api_usd_per_success"] is None


def test_aggregate_repeats_per_task_without_ignoring_failure_cost():
    base = dict(status="completed", decisions=[], matches=0, rejected=0, elapsed_seconds=1,
                tokens=8, tokens_complete=True)
    rows = [dict(base, seed=seed, success=success) for seed, success in
            [(1, True), (1, False), (2, True), (2, True)]]
    result = ab._summary(rows, 3)
    assert result["pass_at_k"] == 1 and result["pass_all_k"] == .5
    assert result["tokens_per_success"] == 32/3
    assert result["seconds_per_success"] == 4/3


def test_explicit_permission_and_distinct_models(tmp_path):
    with pytest.raises(PermissionError):
        ab.benchmark(tmp_path, paper_account="exercise")
    with pytest.raises(ValueError, match="positive"):
        ab.benchmark(tmp_path, paper_orders=True, paper_account="exercise", repeats=True)
    with pytest.raises(ValueError, match="Duplicate"):
        ab.benchmark(tmp_path, paper_orders=True, paper_account="exercise", models=[__file__]*2)
    assert not list(tmp_path.iterdir())


def test_failure_preserves_prior_rejections(tmp_path):
    class RejectedThenInvalid:
        configuration_sha256 = digest("reject-first")

        def propose(self, view):
            return dict(request=view.request, as_of=view.as_of, tokens=1,
                        rule="expand" if view.steps_left == 13 else "invalid")

    model = RejectedThenInvalid()
    for row in (ab._minimal(model, 21401, 72), ab._qah(tmp_path, model, 21401, "LLM10", None)):
        assert row["status"] == "invalid_intent"
        assert ab._finish(row, 13)["rejected"] == 1 and row["tokens"] == 2


def test_pre_dispatch_expiry_is_not_an_order_or_lost_reply(tmp_path, monkeypatch):
    from qfe_infra.paper import operations
    from qfe_infra.paper_mission import _Agent

    check = _Agent.check

    def expire(worker, frame=None):
        if (worker.state["operation"] or {}).get("kind") == "submit":
            raise operations._Halt("budget_exhausted")
        check(worker, frame)

    monkeypatch.setattr(_Agent, "check", expire)
    r = ab._qah(tmp_path, ab._Rule(), 21401, "LLM11", ab.Grant(account="p", clock="replay"))
    assert r["status"] == "budget_exhausted" and r["recovery"] is None
    assert r["submissions"] == 1 and r["orders"] == 0 and not ab._finish(r, 3)["success"]


def test_model_cannot_replace_host_request_by_mutating_view(tmp_path):
    class Mutable:
        configuration_sha256 = digest("mutate")

        def propose(self, view):
            view.__dict__.update(as_of="2030-01-01", request="f"*64)
            return dict(as_of=view.as_of, request=view.request, tokens=1, rule="minimum")

    grant = ab.Grant(account="p", clock="replay")
    for run in (ab._minimal(Mutable(), 21401, 21), ab._qah(tmp_path, Mutable(), 21401, "LLM10", None),
                ab._qah(tmp_path, Mutable(), 21401, "LLM11", grant)):
        assert run["status"] == "stale_intent" and not run["decisions"]
        assert run.get("orders", 0) == 0


def test_unverifiable_rollback_stops_mission_but_preserves_measured_latency(tmp_path, monkeypatch):
    from qfe_infra import mission_clock, portfolio_mission

    monkeypatch.setattr(mission_clock, "_boot_clock", lambda: None)

    wall = iter([200., 199., 199.])
    elapsed = iter([5., 5.375])
    monkeypatch.setattr(portfolio_mission, "time", lambda: next(wall))
    monkeypatch.setattr(ab, "perf_counter", lambda: next(elapsed))
    row = ab._qah(tmp_path, ab._Rule(), 21401, "LLM10", None)
    assert row["status"] == "budget_exhausted" and not row["decisions"]
    assert row["mission_elapsed_seconds"] == 0. and row["elapsed_seconds"] == .375
    summary = ab._summary([dict(ab._finish(row, 13), seed=21401)], 13)
    assert summary["elapsed_seconds"] == .375 and summary["seconds_per_success"] is None
