import json

import numpy as np
import pytest

from qfe_infra import isolated, team_study as study
from qfe_infra.experiments import Registry
from qfe_infra.experiments.archive import canonical, digest


def test_exact_holm_includes_partial_block_and_ties():
    # With nine equal positive totals only the two constant sign vectors reach
    # the observed magnitude. The other two hypotheses share the same signs.
    values = np.ones((86, 3))
    values[-6:] = 10/6
    values[:, 1] *= -1
    values[:, 2] = 0
    assert study._exact(values).tolist() == [6/512, 6/512, 1.]
    for bad in (values[:-1], values[:, :2], values*np.nan):
        with pytest.raises(ValueError, match="Incomplete"):
            study._exact(bad)


def test_must_have_grant_before_writing_or_loading(tmp_path):
    with pytest.raises(PermissionError):
        study.study(tmp_path, models=[tmp_path/"absent"], grant=1)
    with pytest.raises(ValueError):
        study.study(tmp_path, grant=True, max_steps=-1)
    with pytest.raises(ValueError):
        study.study(tmp_path, grant=True, resume=tmp_path/"missing")
    assert not list(tmp_path.iterdir())


def test_team_models_must_match_predeclared_fingerprint(monkeypatch):
    class Model:
        def __init__(self, path):
            self.sha256 = "a"*64

    monkeypatch.setattr(study, "LocalModel", Model)
    assert len(study._workers("model", "a"*64, True)) == 3
    with pytest.raises(ValueError, match="changed"):
        study._workers("model", "b"*64, False)


def test_frozen_panel_resume_and_independent_reconstruction(tmp_path, monkeypatch):
    if isolated.execute(study.formula(1), ((1., 2.),))["status"] == "isolation_unavailable":
        pytest.skip("Linux isolation unavailable")
    args = dict(grant=True, models=(tmp_path/"missing",))
    root = study.study(tmp_path, max_steps=12, **args)
    plan = json.loads((root/"plan.json").read_text())
    snapshot = json.loads((root/"samples.json").read_text())
    first, missing = json.loads((root/"results.json").read_text())["results"]
    assert first["single"]["calls"] == first["team"]["calls"] == 12
    assert not first["matched_cost"] and first["correct_delta"] is None
    assert missing["single"]["status"] == missing["team"]["status"] == "unavailable"
    pairs = study.evidence(root, plan)
    assert pairs["persistence"]["first"]["trials"][2]["p_holm"] == 28/512
    assert snapshot["persistence"][0]["trials"][2]["p_holm"] == .047
    assert all(row["verdict"] == "withheld" for row in pairs["short"]["replication"])
    assert plan["holdout"] == "sealed"
    monkeypatch.setattr(study.discovery, "_evaluate", lambda *args: pytest.fail("new trial during resume"))
    monkeypatch.setattr(study, "revision", lambda: dict(plan["revision"], commit="documentation-only"))
    assert study.study(tmp_path, resume=root, **args) == root
    result = json.loads((root/"results.json").read_text())
    assert result["evidence_sha256"] == digest(pairs)
    completed = result["results"][0]
    assert completed["matched_cost"] and completed["correct_delta"] == 0
    for mode in ("single", "team"):
        arm = completed[mode]
        assert first[mode]["decisions"] == arm["decisions"][:12]
        assert arm["status"] == "completed" and arm["calls"] == 36 and arm["tokens"] == 0
        assert arm["summary"]["admitted"] == 9 and arm["summary"]["abstained"] == 3
        assert arm["summary"]["all_correct"] == 12
    registry = Registry(root/"registry")
    assert sum(len(registry.history(e["id"])) for e in registry.catalog()) == 48
    assert len(registry.catalog()) == 8
    (root/"0-team").rename(root/"offline")
    with pytest.raises(ValueError, match="ledger"):
        study.study(tmp_path, resume=root, **args)
    (root/"offline").rename(root/"0-team")
    with pytest.raises(ValueError, match="Changed"):
        study.study(tmp_path, resume=root, grant=True, models=())
    report = root/"samples.json"
    original = report.read_text()
    receipt = json.loads((root/"receipt.json").read_text())
    for column, value in (("p_holm", .99), ("mean_ic", 1.), ("outcome_sha256", "0"*64)):
        tampered = json.loads(original)
        tampered["reversal"][0]["trials"][0][column] = value
        report.write_text(canonical(tampered))
        (root/"receipt.json").write_text(canonical(dict(receipt, samples=digest(tampered))))
        with pytest.raises(ValueError, match="Invalid|Unverified"):
            study.evidence(root, plan)
    report.write_text(original)
    (root/"receipt.json").write_text(canonical(receipt))
    data = next((root/"registry"/"inputs").glob("*.parquet"))
    data.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        study.study(tmp_path, resume=root, **args)
