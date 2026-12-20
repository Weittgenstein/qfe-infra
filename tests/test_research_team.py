import json

import pytest

from qfe_infra import research_team as rt
from qfe_infra.experiments.archive import digest
from qfe_infra.experiments.registry import ExperimentBusy
from qfe_infra.mission_store import MissionStore
from qfe_infra.qah import Decision


@pytest.fixture
def pairs():
    """A disagreement at the Holm boundary and two failed short-training trials."""
    result = {}
    for case, (_, _, seeds) in rt.SCENARIOS.items():
        pair = result[case] = {}
        for sample, seed in zip(("first", "second"), seeds, strict=True):
            failed = case == "short"
            trials = []
            for i, (name, (w, d)) in enumerate(zip(rt.NAMES, rt.RULE, strict=True)):
                mean, p, verdict = [(.1, .05, "supported"), (-.15, .02, "refuted"),
                                    (.2, .051, "inconclusive")][i]
                if i == 0 and case == "reversal" and sample == "second":
                    mean, verdict = -.1, "refuted"
                failure = failed and i == 2
                if failure:
                    mean, p = None, 1.
                trials.append(dict(name=name, direction=d, window=w, family_failed=failed,
                                   status="failed" if failure else "succeeded", mean_ic=mean,
                                   testable=not failure, p_holm=p, original=10*seed+i, replay=10*seed+i+3,
                                   outcome_sha256=digest([seed, i]), reason="Never forward this note.",
                                   verdict="withheld" if failed else verdict))
            pair[sample] = dict(seed=seed, experiment=digest(["experiment", seed]), input_sha256=digest(seed),
                                pin=None if failed else digest(["pin", seed]), trials=trials)
        pair["replication"] = []
        for a, b in zip(pair["first"]["trials"], pair["second"]["trials"], strict=True):
            labels = [a["verdict"], b["verdict"]]
            pair["replication"].append(dict(name=a["name"], evidence=labels,
                                            verdict=labels[0] if labels[0] == labels[1] else "inconclusive"))
    return result


class Reader:
    sha256 = digest("test reader")

    def __init__(self, override=None):
        self.override = override
        self.prompts = []

    def choose(self, prompt, letters, tokens_left):
        self.prompts.append(prompt)
        assert letters == rt.LETTERS and tokens_left == 512
        choice = self.override or rt.Rule().choose(prompt, letters, tokens_left).action
        return Decision(action=choice, tokens=83)


def test_matching_budgets_and_blinded_handoffs(tmp_path, pairs):
    one = Reader()
    three = [Reader() for _ in range(3)]
    solo = rt.run(tmp_path/"solo", pairs, one, grant=True)
    team = rt.run(tmp_path/"team", pairs, *three, grant=True)
    assert solo["mode"] == "single" and team["mode"] == "team"
    assert solo["evidence_sha256"] == team["evidence_sha256"] == digest(pairs)
    assert solo["results"] == team["results"]
    for arm in (solo, team):
        assert arm["calls"] == arm["call_limit"] == 36 and arm["status"] == "completed"
        assert arm["tokens"] == 36*83 and arm["tokens_complete"] and arm["token_limit"] == 36*512
        assert arm["summary"] == dict(slots=12, review_correct=24, arbitration_correct=12,
                                      all_correct=12, abstained=3, rejected=0, admitted=9, conflicts=1,
                                      corrected=0, evidence_conflicts=1, unsupported=0, false_refutations=0, missing=0)
        assert len({r["task_id"] for r in arm["decisions"]}) == 36
        assert all(len(r["parents"]) == 2 for r in arm["decisions"][24:])
        for receipt in arm["decisions"]:
            assert receipt["receipt_sha256"] == digest({k: v for k, v in receipt.items() if k != "receipt_sha256"})
        for i, receipt in enumerate(arm["decisions"][24:]):
            assert receipt["parents"] == [arm["decisions"][j]["receipt_sha256"] for j in (i, i+12)]
    assert one.prompts[:12] == three[0].prompts and one.prompts[24:] == three[2].prompts
    assert "Prior vote = A " in one.prompts[12] and "Prior vote = X " in three[1].prompts[0]
    assert all(not r["parents"] for r in team["decisions"][:24])
    assert all(len(r["parents"]) == 1 for r in solo["decisions"][12:24])
    assert [r["owner"] for r in team["decisions"]] == ["author"]*12 + ["reviewer"]*12 + ["arbiter"]*12
    for worker in three:
        assert len(worker.prompts) == 12
        for prompt in worker.prompts:
            assert all(x not in prompt for x in ("reversal", "persistence", "short", '"null"',
                                                  "FAST", "Never forward", "seed", "sha256"))
            samples = [json.loads(line[7:]) for line in prompt.splitlines() if line.startswith("Sample ")]
            assert len(samples) == (2 if worker is three[2] else 1)
            assert all(set(x) == {"family_failed", "p_holm", "mean_ic", "testable"} for x in samples)


def test_adjudicate_conflicts_from_evidence_and_reject_unanimous_errors(tmp_path, pairs):
    corrected = rt.run(tmp_path/"mixed", pairs, Reader("supported"), Reader("refuted"), Reader(), grant=True)
    summary = corrected["summary"]
    assert summary["conflicts"] == 12 and summary["arbitration_correct"] == 12
    assert summary["review_correct"] < 24 and summary["corrected"] == 11
    assert corrected["results"][0]["decision"] == "inconclusive"
    assert corrected["results"][1]["answers"] == ["supported", "refuted"]
    assert corrected["results"][1]["decision"] == "refuted"
    assert corrected["results"][-1]["reason"] == "abstained"
    wrong = rt.run(tmp_path/"same", pairs, Reader("supported"), grant=True)
    assert wrong["summary"]["conflicts"] == 0
    assert wrong["summary"]["rejected"] == wrong["summary"]["unsupported"] == 10
    assert all(r["decision"] == "supported" and r["admitted"] == (r["expected"] == "supported")
               for r in wrong["results"])


def test_grant_ownership_and_fingerprint(tmp_path, pairs):
    worker = Reader()
    with pytest.raises(PermissionError):
        rt.run(tmp_path, pairs, worker, grant=1)
    with pytest.raises(ValueError):
        rt.run(tmp_path, pairs, worker, grant=True, max_steps=True)
    for team in [(worker, worker, Reader()), (worker, Reader(), None), (worker, Reader(), rt.Rule())]:
        with pytest.raises(ValueError):
            rt.run(tmp_path, pairs, *team, grant=True)
    assert not list(tmp_path.iterdir()) and not worker.prompts


def test_pause_resume_and_audit_preserve_cost_and_plan(tmp_path, pairs):
    w = Reader()
    first = rt.run(tmp_path, pairs, w, grant=True, max_steps=12)
    assert first["status"] == "paused" and first["summary"]["missing"] == 12
    audit = dict(team=False, model_sha256=w.sha256)
    assert rt.audit(tmp_path, pairs, **audit) == first
    with pytest.raises(PermissionError):
        rt.run(tmp_path, pairs, w)
    with pytest.raises(ValueError, match="Changed plan"):
        rt.run(tmp_path, pairs, w, Reader(), Reader(), grant=True)
    with pytest.raises(ValueError, match="Changed plan"):
        rt.run(tmp_path, pairs, rt.Rule(), grant=True)
    row = pairs["null"]["first"]["trials"][0]
    row["mean_ic"] = .11
    with pytest.raises(ValueError, match="Changed plan"):
        rt.run(tmp_path, pairs, w, grant=True)
    row["mean_ic"] = .1
    other = Reader()
    assert rt.run(tmp_path, pairs, other, grant=True, max_steps=15)["calls"] == 27
    result = rt.run(tmp_path, pairs, other, grant=True)
    assert result["tokens"] == 36*83 and result["decisions"][:12] == first["decisions"]
    assert rt.run(tmp_path, pairs, other, grant=True) == rt.audit(tmp_path, pairs, **audit) == result
    assert len(w.prompts) == 12 and len(other.prompts) == 24


def test_only_one_writer_and_no_reissue_after_crash(tmp_path, pairs, monkeypatch):
    w = Reader()
    save = MissionStore.save

    def interrupt(store, state, kind, **fields):
        if kind == "settled":
            with pytest.raises(ExperimentBusy):
                rt.run(tmp_path, pairs, w, grant=True)
            raise KeyboardInterrupt
        save(store, state, kind, **fields)

    monkeypatch.setattr(MissionStore, "save", interrupt)
    with pytest.raises(KeyboardInterrupt):
        rt.run(tmp_path, pairs, w, grant=True)
    result = rt.run(tmp_path, pairs, w, grant=True)
    assert result["status"] == "inference_failed" and result["calls"] == len(w.prompts) == 1
    assert result["decisions"][-1]["error"] == "unconfirmed" and not result["tokens_complete"]
    assert result["summary"]["missing"] == 12 and result["summary"]["admitted"] == 0


def test_cancellation_while_paused_is_terminal(tmp_path, pairs):
    worker = Reader()
    paused = rt.run(tmp_path, pairs, worker, grant=True, max_steps=25)
    assert paused["summary"]["admitted"] == 1
    MissionStore(tmp_path/"ledger", paused["mission_id"]).cancel()
    stopped = rt.audit(tmp_path, pairs, team=False, model_sha256=worker.sha256)
    assert stopped["status"] == "cancelled" and not stopped["summary"]["admitted"]
    assert rt.run(tmp_path, pairs, worker, grant=True) == stopped
    assert stopped["calls"] == len(worker.prompts) == 25 and stopped["tokens"] == 25*83


@pytest.mark.parametrize("when,calls", [("claimed", 0), ("inference", 1), ("terminal", 36)])
def test_cancellation_races_preserve_actual_costs(tmp_path, pairs, monkeypatch, when, calls):
    save = MissionStore.save

    def cancel(store, state, kind, **fields):
        if kind == when == "terminal":
            store.cancel()
        save(store, state, kind, **fields)
        if kind == when == "claimed":
            store.cancel()

    class Cancellable(Reader):
        def choose(self, *args):
            if when == "inference":
                rt._store(tmp_path).cancel()
            return super().choose(*args)

    monkeypatch.setattr(MissionStore, "save", cancel)
    worker = Cancellable()
    stopped = rt.run(tmp_path, pairs, worker, grant=True)
    assert stopped["status"] == "cancelled" and stopped["summary"]["admitted"] == 0
    assert rt.run(tmp_path, pairs, worker, grant=True) == stopped
    assert len(worker.prompts) == stopped["calls"] == calls and stopped["tokens"] == 83*calls


@pytest.mark.parametrize("bad,error", [
    (None, "invalid_result"), (Decision(action="open_holdout", tokens=1), "invalid_action"),
    (Decision(action="supported", tokens=0), "invalid_usage"),
    (Decision(action="supported", tokens=513), "invalid_usage"),
    (Decision.model_construct(action="supported", tokens=True), "invalid_usage"),
    (RuntimeError("do not expose the adapter error"), "inference_error")])
def test_no_invalid_answer_or_hidden_retry(tmp_path, pairs, bad, error):
    class Broken(Reader):
        def choose(self, *args):
            self.prompts.append(args[0])
            if isinstance(bad, Exception):
                raise bad
            return bad

    broken = Broken()
    w = Reader()
    result = rt.run(tmp_path, pairs, w, Reader(), broken, grant=True)
    assert result == rt.run(tmp_path, pairs, w, Reader(), broken, grant=True)
    assert result["calls"] == 25 and len(broken.prompts) == 1 and result["status"] == "inference_failed"
    assert result["decisions"][-1]["error"] == error and result["summary"]["arbitration_correct"] == 0
    assert result["tokens_complete"] == (error == "invalid_action")
    assert "do not expose" not in str(result)


@pytest.mark.parametrize("corruption", ["sample", "receipt", "verdict", "pair", "nan", "failure", "partial"])
def test_reject_invalid_evidence_before_dispatch(tmp_path, pairs, corruption):
    pair = pairs["reversal"]
    row = pair["first"]["trials"][0]
    if corruption == "sample":
        pair["second"]["input_sha256"] = pair["first"]["input_sha256"]
    elif corruption == "receipt":
        row["replay"] = row["original"]
    elif corruption == "verdict":
        row["verdict"] = "refuted"
    elif corruption == "pair":
        pair["replication"][0]["verdict"] = "supported"
    elif corruption == "nan":
        row["p_holm"] = float("nan")
    elif corruption == "failure":
        pairs["short"]["first"]["trials"][0]["family_failed"] = False
    else:
        pair["second"]["trials"].pop()
    worker = Reader()
    with pytest.raises(ValueError):
        rt.run(tmp_path, pairs, worker, grant=True)
    assert not worker.prompts and not list(tmp_path.iterdir())


def test_missing_ledger_does_not_restart_spending(tmp_path, pairs):
    w = Reader()
    rt.run(tmp_path, pairs, w, grant=True, max_steps=1)
    (tmp_path/"ledger").rename(tmp_path/"archived")
    with pytest.raises(ValueError, match="ledger"):
        rt.run(tmp_path, pairs, w, grant=True)
    assert len(w.prompts) == 1


@pytest.mark.parametrize("corruption", ["parents", "action", "role"])
def test_receipt_bound_to_prompt_dependency_and_role(tmp_path, pairs, corruption):
    result = rt.run(tmp_path, pairs, rt.Rule(), grant=True)
    assert result["tokens"] == 0 and result["summary"]["all_correct"] == 12
    store = MissionStore(tmp_path/"ledger", result["mission_id"])
    state = store.load()
    if corruption == "parents":
        state["decisions"][24]["claim"]["parents"].reverse()
    elif corruption == "role":
        state["decisions"][24]["claim"]["owner"] = "arbiter"
    else:
        state["decisions"][-1]["action"] = "supported"
    store.save(state, "modified")
    with pytest.raises(ValueError, match="Invalid task receipt"):
        rt.audit(tmp_path, pairs, team=False, model_sha256=rt.Rule.sha256)
