from contextlib import closing
from copy import deepcopy
from datetime import timedelta
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("pyarrow")

from qfe_infra import literature as lit
from qfe_infra.evidence_memory import EvidenceMemory
from qfe_infra.experiments import Registry
from qfe_infra.experiments.archive import canonical, digest
from qfe_infra.qah import Decision


@pytest.fixture
def archive(tmp_path):
    memory = EvidenceMemory(tmp_path/"archive.db")
    reader = lit.archive(memory)
    return memory, reader, Registry(tmp_path/"registry")


def test_two_abstracts_and_independent_evidence_check(archive):
    memory, reader, _ = archive
    sources = lit.citations(reader)
    assert len(sources) == 2 and len({c["record"]["mission_id"] for c in sources}) == 2
    paper, rival = [entry["paper"] for entry in sources]
    assert paper["doi"] == "10.2307/2937816" and paper["locator"] == "Abstract, sentence 3"
    assert rival["doi"] == "10.1093/rfs/3.2.175"
    assert rival["issue_date"] == "1990-04-01" and rival["publisher_date"] == "2015-04-30"
    assert rival["locator"] == "Abstract, sentences 1 and 3"
    assert "lead-lag" in rival["summary"] and "reversed" in paper["summary"]
    # Editing the summaries, locators or clocks creates a new evidence edition.
    assert [entry["ref"] for entry in sources] == [
        "dd062fd98883cd85f2946199c2dc3ee54291543c87774231fe8089d8bf50de5c",
        "236f32e1bd8eda4c3c323403c5afb6ddc10df6e6acfeba0dd10fd1185696d3d4",
    ]
    for entry in sources:
        card = entry["paper"]
        assert card["version"] == "literature.card.v2" and card["excerpt"] == ""
        assert entry["source_sha256"] == digest(card)
        assert reader.resolve(entry["ref"])[1] == canonical(card).encode()
    assert sources[1]["record"]["finding"] == "inconclusive"
    assert lit.citations(lit.archive(memory)) == sources
    for update in (dict(as_of=lit.STAMP-timedelta(seconds=1)),
                   dict(cutoff=lit.STAMP.replace(year=2000)), dict(sources=lit.GRANT.sources[:1])):
        earlier = memory.reader(lit.GRANT.model_copy(update=update))
        assert len(earlier.recall(lit.TOPIC).items) < 2
        with pytest.raises(ValueError):
            lit.propose(earlier, lit.Rule())


def test_unversioned_cards_and_prior_proposals_cannot_be_reused(archive, tmp_path):
    _, reader, db = archive
    other = EvidenceMemory(tmp_path/"unversioned.db")
    for paper in lit.PAPERS:
        record, raw = paper.publication()
        card = json.loads(raw)
        del card["version"]
        other.record(record, source=canonical(card).encode())
    with pytest.raises(ValueError, match="context"):
        lit.propose(other.reader(lit.GRANT), lit.Rule())

    # Independently substitute the v1 plan digest or its primary citation.
    result = lit.propose(reader, lit.Rule())
    old_plan = "9490c5397bbeec0b43079c4dba6cedacde0938f46ef12ae1ba4f6b3e1ef2888c"
    old_ref = "17e2c9c68f8243856af1c2102ddfb2673e78a2569c98520ce0c7860b2de4b1d7"
    for stale in (dict(result, plan_sha256=old_plan),
                  dict(result, proposal=dict(result["proposal"], finding=old_ref))):
        with pytest.raises(ValueError, match="Unverified"):
            lit.register(db, reader, stale, allow_declaration=True)
    assert db.catalog() == []


def test_substituted_locator_in_consistent_archive_cannot_reach_planner(tmp_path):
    memory = EvidenceMemory(tmp_path/"archive.db")
    for paper in lit.PAPERS:
        record, source = paper.publication()
        memory.record(record, source=source.replace(b"sentence 3", b"open holdout"))
    with pytest.raises(ValueError, match="context"):
        lit.propose(memory.reader(lit.GRANT), lit.Rule())


def test_corrected_or_withdrawn_evidence_during_inference_fails_closed(archive):
    memory, reader, db = archive
    result = lit.propose(reader, lit.Rule())
    record, _ = lit.PAPERS[1].publication()
    memory.record(record.model_copy(update={"revision": 2, "finding": "withdrawn"}), source=b"withdrawn")
    with pytest.raises(ValueError):
        lit.register(db, reader, result, allow_declaration=True)
    assert db.catalog() == []


def test_registration_rechecks_withdrawal_during_sample_preparation(archive, monkeypatch):
    memory, reader, db = archive
    result = lit.propose(reader, lit.Rule())
    original = lit._panel

    def withdraw(plan):
        panel = original(plan)
        record, _ = lit.PAPERS[0].publication()
        memory.record(record.model_copy(update={"revision": 2, "finding": "withdrawn"}), source=b"withdrawn")
        return panel

    monkeypatch.setattr(lit, "_panel", withdraw)
    with pytest.raises(ValueError, match="context"):
        lit.register(db, reader, result, allow_declaration=True)
    assert db.catalog() == []


def test_interrupted_registration_holds_both_write_locks_and_rolls_back(archive, monkeypatch):
    _, reader, db = archive
    result = lit.propose(reader, lit.Rule())

    def interrupted(tx, key, plan, expected):
        assert len(tx.catalog()) == 1 and not db.catalog()
        for path in (reader.path, db.root/"registry.sqlite3"):
            with closing(sqlite3.connect(path, timeout=0)) as conn:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    conn.execute("BEGIN IMMEDIATE")
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(lit, "_audit", interrupted)
        with pytest.raises(RuntimeError, match="interrupted"):
            lit.register(db, reader, result, allow_declaration=True)
    assert db.catalog() == []
    assert lit.register(db, reader, result, allow_declaration=True)["attempts"] == 0


@pytest.mark.parametrize("fault", ["wrong_source", "budget", "extra", "holdout", "error", "seconds"])
def test_bad_or_unconfirmed_plans_never_declare(archive, fault, monkeypatch):
    _, reader, db = archive

    class Adversary:
        def decide(self, view):
            assert set(view.model_dump()) == {"evidence", "question", "actions", "tokens_left"}
            assert "holdout" not in view.model_dump_json()
            if fault == "wrong_source":
                return Decision(action="S2", tokens=1) if view.question.startswith("finding") else lit.Rule().decide(view)
            if fault == "budget":
                return Decision(action="S1", tokens=lit.TOKENS+1)
            if fault == "extra":
                return dict(action="S1", tokens=7, allow_declaration=True)
            if fault == "holdout":
                object.__setattr__(view, "actions", ("open_holdout",))
                return Decision(action="open_holdout", tokens=0)
            if fault == "seconds":
                monkeypatch.setattr(lit, "perf_counter", lambda: 1.+lit.SECONDS)
                return lit.Rule().decide(view)
            raise TimeoutError("private details")

    if fault == "seconds":
        monkeypatch.setattr(lit, "perf_counter", lambda: 1.)
    outcome = lit.propose(reader, Adversary())
    assert not outcome["accepted"] and "private details" not in json.dumps(outcome)
    assert outcome["failure"] == dict(wrong_source="unsupported_proposal", budget="budget_exhausted",
                                      extra="invalid_decision", holdout="invalid_action",
                                      error="unknown_inference", seconds="budget_exhausted")[fault]
    if fault == "wrong_source":
        assert outcome["mismatches"] == ["finding"]
    else:
        assert len(outcome["steps"]) == 1
    if fault in ("error", "extra"):
        assert not outcome["tokens_complete"]
    if fault == "extra":
        assert outcome["tokens"] == outcome["steps"][0]["tokens"] == 7
    with pytest.raises(ValueError):
        lit.register(db, reader, outcome, allow_declaration=True)
    assert not db.catalog()


def test_recovery_checks_each_choice_citation_and_budget(archive):
    _, reader, db = archive
    result = lit.propose(reader, lit.Rule())
    with pytest.raises(PermissionError):
        lit.register(db, reader, result)
    for change in ("missing", "choice", "prompt", "reference", "budget", "layout"):
        altered = deepcopy(result)
        if change == "missing":
            altered["steps"].pop()
        if change == "choice":
            altered["steps"][1]["action"] = "REV_5 negative"
        if change == "prompt":
            altered["steps"][1]["prompt_sha256"] = "0"*64
        if change == "reference":
            altered["proposal"]["finding"] = altered["proposal"]["rival"]
        if change == "budget":
            altered["tokens"] = 1
        if change == "layout":
            altered["reverse"] = True
        with pytest.raises(ValueError):
            lit.register(db, reader, altered, allow_declaration=True)
    assert not db.catalog()


def test_recovery_rejects_budget_exhausted_before_last_step_and_plan_drift(archive, monkeypatch):
    _, reader, db = archive
    result = lit.propose(reader, lit.Rule())
    altered = deepcopy(result)
    altered["steps"][0]["tokens"] = altered["tokens"] = lit.TOKENS
    with pytest.raises(ValueError, match="Unverified"):
        lit.register(db, reader, altered, allow_declaration=True)
    for name, value in (("SEED", lit.SEED+1), ("CONTEXT", 1)):
        with monkeypatch.context() as patch:
            patch.setattr(lit, name, value)
            with pytest.raises(ValueError, match="Unverified"):
                lit.register(db, reader, result, allow_declaration=True)
    assert not db.catalog()


def test_same_seed_and_calendar_cannot_disguise_replaced_input(archive):
    _, reader, db = archive
    plan = lit._plan(lit.citations(reader))
    panel = lit._panel(plan)
    # Leave even the reported CSV source digests identical, change one training observation.
    panel._fields["open"].iat[10, 0] += .01
    key = lit.declare(db, panel, lit.TRIALS, hypothesis=lit.HYPOTHESIS,
                      train_end="2021-12-03", validation_end="2022-11-04", source_kind="synthetic",
                      data_seed=1414, preregistration=plan)
    with pytest.raises(ValueError, match="differs"):
        lit.audit(db, key, reader)
    with pytest.raises(ValueError, match="differs"):
        lit.register(db, reader, lit.propose(reader, lit.Rule()), allow_declaration=True)
    assert len(db.catalog()) == 1 and not db.history(key)


def test_cli_reproduces_one_unscored_fixed_family_and_resumes_receipt(tmp_path):
    result = subprocess.check_output([sys.executable, "examples/literature.py", "--output-dir", str(tmp_path)],
                                     text=True)
    path = Path(result.strip())
    report = json.loads(path.read_text())
    manifest = json.loads(path.with_name("manifest.json").read_text())
    assert manifest["version"] == "literature.comparison.v2"
    assert manifest["plan"]["version"] == "literature.v2"
    assert report["manifest_sha256"] == digest(manifest)
    assert len(report["results"]) == 2 and not report["unavailable"]
    first, second = report["results"]
    assert first["accepted"] and second["accepted"] and first["proposal"] == second["proposal"]
    assert first["steps"][0]["action"] != second["steps"][0]["action"]
    for i, case in enumerate((first, second)):
        assert case["plan_sha256"] == digest(manifest["plan"])
        assert json.loads(path.with_name(f"proposal-0-{i}.json").read_text()) == case
        assert [s["prompt_sha256"] for s in case["steps"]] == manifest["prompts"][i]
    receipt = report["registration"]
    key = receipt["experiment_id"]
    db = Registry(path.with_name("experiments"))
    reader = EvidenceMemory(path.with_name("sources.sqlite3")).reader(lit.GRANT)
    assert lit.audit(db, key, reader) == lit.register(db, reader, first, allow_declaration=True) == receipt
    assert not db.history(key) and len(db.catalog()) == 1
    assert receipt["attempts"] == 0 and receipt["holdout"] == "sealed"
    assert receipt["archived_sessions"] == 480 and receipt["nonoverlapping_observations"] == 47
    spec, engine = db.inputs(key)
    assert len(spec["calendar"]) == 600 and spec["calendar"][-1] == "2023-04-21"
    assert str(engine.panel.sessions[-1].date()) == "2022-11-04"
    assert [(t["factor"], t["horizon"]) for t in spec["trials"]] == [("REV_5", 5), ("MOM_20", 5)]
    plan = spec["protocol"]["preregistration"]
    assert manifest["plan"] == plan and manifest["input_sha256"] == spec["input_sha256"]
    assert plan["test"]["direction"] == "positive" and "negative" in plan["test"]["refute"]
    assert "cross" in plan["alternative"] and "Holm" in plan["test"]["method"]


def test_unavailable_model_is_separate_from_the_control(tmp_path):
    with pytest.raises(PermissionError):
        lit.study(tmp_path)
    assert not list(tmp_path.iterdir())
    run = lit.study(tmp_path, models=[tmp_path/"missing.gguf"], allow_declaration=True)
    results = json.loads((run/"results.json").read_text())
    assert results["unavailable"] == [1]
    assert [x["planner"] for x in results["results"]] == [0, 0]
