from datetime import timedelta
import json

import pytest

from qfe_infra.evidence_memory import EvidenceMemory, Grant, reliability_source
from qfe_infra.experiments import FactorTrial, Registry, reliability
from qfe_infra.experiments.reliability import ReliabilityPlan, declare, freeze
from qfe_infra.research.demo import demo


def test_no_backdating_or_mismatched_citations(tmp_path, monkeypatch):
    db = Registry(tmp_path / "registry")
    panel = demo(tmp_path, count=6, periods=160)
    key = declare(db, panel, [FactorTrial("REV_5", 1), FactorTrial("MOM_20", 1)],
                  hypothesis="Positive net Sharpe", train_end=panel.sessions[64],
                  validation_end=panel.sessions[129], plan=ReliabilityPlan(paths=3))
    prepared = []
    write = reliability.save_tables

    def publish_files(*args):
        prepared.append(write(*args))
        return prepared[-1]

    def clock():
        assert (prepared[0] / "summary.json").is_file()
        assert (prepared[0] / "null_dependent.csv").is_file()
        return "2026-12-15T02:00:00+00:00"

    monkeypatch.setattr(reliability, "save_tables", publish_files)
    monkeypatch.setattr(reliability, "_now", clock)
    folder = freeze(db, key)
    row, payload = reliability_source(db, key, expected_sha256=folder.name)
    report = json.loads(payload)
    assert row.topic == "validation_dsr_at_least_one_minus_alpha"
    assert (row.finding == "support") == (report["diagnostics"]["dsr"] >= .95)
    assert row.observed_at == panel.sessions[129]
    assert row.observed_at < row.published_at == row.received_at
    assert report["holdout"] == "sealed"
    memory = EvidenceMemory(tmp_path / "memory.sqlite3")
    ref = memory.record(row, source=payload)
    grant = Grant(reader="second_study", sources=(key,), topics=(row.topic,),
                  cutoff=row.published_at, as_of=row.received_at)
    view = memory.reader(grant)
    assert view.recall(row.topic).items[0].ref == ref
    assert view.verify(ref, source=payload) == row
    for limits in (dict(cutoff=row.observed_at), dict(as_of=row.received_at-timedelta(microseconds=1)),
                   dict(sources=())):
        denied = memory.reader(grant.model_copy(update=limits))
        assert denied.recall(row.topic).items == ()
        with pytest.raises(ValueError):
            denied.resolve(ref)
    for wrong in (None, "0"*64):
        with pytest.raises(ValueError):
            reliability_source(db, key, expected_sha256=wrong)
    # The reader can still retrieve the historical bytes. Re-attestation must fail.
    (folder / "scores.csv").write_bytes(b"replacement")
    with pytest.raises(ValueError, match="checksum"):
        reliability_source(db, key, expected_sha256=folder.name)
    assert len(db.history(key)) == 4
