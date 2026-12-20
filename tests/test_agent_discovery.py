import json

import pytest

from qfe_infra import agent_discovery as ad, isolated
from qfe_infra.experiments.archive import digest
from qfe_infra.qah import Decision


def test_grant_and_preregistered_scope(tmp_path):
    with pytest.raises(PermissionError):
        ad.study(tmp_path, grant=1)
    assert not list(tmp_path.iterdir())
    for family in (((1, -1), (2, -1), (20, 1)), ((1, True), (5, -1), (20, 1)), ad.RULE[:2]):
        with pytest.raises(ValueError):
            ad._declare(None, family, "null", 1605, "hash", 0)
    with pytest.raises(ValueError):
        ad._declare(None, ad.RULE, "null", 1603, "hash", 0)


def test_bounded_choices_do_not_reveal_data_or_scenario():
    class Policy:
        def choose(self, prompt, letters, remaining):
            assert all(label not in prompt for label in ("rho", "1601", "observed", "seed"))
            assert remaining == ad.TOKENS-2*(len(log)-1)
            return Decision(action=letters["B"], tokens=2)

    log = []
    assert ad._propose(Policy(), log) == ((1, 1), (5, 1), (15, 1))
    assert len(log) == 3 and sum(x["tokens"] for x in log) == 6
    with pytest.raises(ValueError):
        ad._propose(Policy(), [{"tokens": ad.TOKENS}])


@pytest.mark.parametrize("action,tokens", [("other", 1), ("1 days reversal", 0), ("1 days reversal", 6145)])
def test_bad_decision_never_gets_a_replacement(action, tokens):
    class Policy:
        def choose(self, *args):
            return Decision(action=action, tokens=tokens)

    log = []
    with pytest.raises(ValueError):
        ad._propose(Policy(), log)
    assert len(log) == 1 and not log[0]["completed"]


def test_unvalidated_decision_cannot_refund_tokens():
    class Policy:
        def choose(self, *args):
            return Decision.model_construct(action="other", tokens=-2)

    log = [{"tokens": 3}]
    with pytest.raises(ValueError):
        ad._propose(Policy(), log)
    assert len(log) == 2 and sum(d["tokens"] for d in log) == 3
    assert not log[-1]["completed"]


def test_refutation_and_replication_require_two_matching_samples():
    assert ad._verdict(False, 1., True, .001) == "withheld"
    assert ad._verdict(True, -.5, True, .05) == "refuted"
    assert ad._verdict(True, .5, False, .01) == "inconclusive"
    assert ad._verdict(True, .5, True, .051) == "inconclusive"
    assert ad._verdict(True, .5, True, .01) == "supported"
    row = dict(name="FAST", window=1, direction=-1, verdict="supported")
    first = dict(seed=1, input_sha256="first", trials=[row])
    second = dict(seed=2, input_sha256="other", trials=[dict(row, verdict="refuted")])
    assert ad._pair(first, second)[0]["verdict"] == "inconclusive"
    for bad in (dict(second, seed=1), dict(second, input_sha256="first"),
                dict(second, trials=[dict(row, direction=1)])):
        with pytest.raises(ValueError):
            ad._pair(first, bad)


def test_no_attempts_without_verified_execution(tmp_path, monkeypatch):
    db = ad.Registry(tmp_path/"registry")
    key = ad._declare(db, ad.RULE, "null", 1605, "test", 0)
    monkeypatch.setattr(ad, "check", lambda *args: dict(status="isolation_unavailable"))
    with pytest.raises(ValueError, match="isolation_unavailable"):
        ad._evaluate(db, key)
    assert db.history(key) == []


def test_expected_failure_does_not_cover_runtime_errors(monkeypatch):
    monkeypatch.setattr(ad, "independent", lambda *args, **kw: dict(status="failed", train_days=16))
    spec = dict(split=dict(train_end=None, validation_end=None))
    bad = dict(status="failed", outcome=dict(status="failed", error="ValueError"))
    with pytest.raises(ValueError, match="Unexpected trial failure"):
        ad._replicate(None, None, bad, None, spec, 15, -1)


def test_failed_reviewer_gets_no_credit(monkeypatch):
    entry = dict(decisions=[], model_sha256="missing")
    monkeypatch.setattr(ad, "_load", lambda *args: (_ for _ in ()).throw(ValueError("offline")))
    sample = dict(trials=[dict(verdict="supported", status="succeeded")])
    pairs = dict(null=dict(first=sample, second=sample, replication=[dict(verdict="supported")]))
    r = ad._review("missing", entry, pairs)
    assert entry["status"] == "review_failed" and r["null_flags"] == 1
    assert r["correct"] == r["answered"] == 0 and r["slots"] == 1


def test_paired_benchmark_records_failures_and_freezes_complete_families(tmp_path):
    if isolated.execute(ad.formula(1), ((1., 2.),))["status"] == "isolation_unavailable":
        pytest.skip("Linux isolation unavailable")
    root = ad.study(tmp_path, grant=True, models=[tmp_path/"missing"])
    plan, keys, results = (json.loads((root/f"{k}.json").read_text())
                           for k in ("plan", "declarations", "results"))
    assert digest(plan) == results["plan_sha256"] and digest(keys) == results["declarations_sha256"]
    assert list(keys) == ["0"] and len(keys["0"]) == 4 and plan["holdout"] == "sealed"
    report, missing = results["planners"]
    assert missing["status"] == "proposal_unavailable" and "trials" not in missing
    assert report["trials"] == report["replays"] == plan["trials"] == 24
    assert report["summary"]["failed"] == 2 and report["summary"]["null_flags"] == 0
    assert report["summary"]["correct"] == 12 and sum(report["summary"]["replicated"].values()) == 12
    db = ad.Registry(root/"registry")
    for name, pair in report["pairs"].items():
        for j, data in enumerate((pair["first"], pair["second"])):
            key = keys["0"][name][j]
            assert data["experiment"] == key and len(db.history(key)) == 6
            spec, engine = db.inputs(key)
            assert len(engine.panel.sessions) == 240
            assert spec["protocol"]["preregistration"]["plan_sha256"] == digest(plan)
            assert all(r["program"]["isolated"] for r in data["trials"])
            if name == "short":
                assert data["pin"] is None and all(r["verdict"] == "withheld" for r in data["trials"])
                assert [r["days"] for r in data["trials"]] == [203, 203, 0]
                assert data["trials"][-1]["p_holm"] == 1.
            else:
                assert ad.reliability.verify_frozen(db, key, expected_sha256=data["pin"])["holdout"] == "sealed"
                assert all(r["days"] == 86 for r in data["trials"])
        if name in ("reversal", "persistence"):
            assert pair["replication"][0]["verdict"] == ("supported" if name == "reversal" else "refuted")
    with pytest.raises(ValueError, match="fresh"):
        ad._evaluate(db, key)
