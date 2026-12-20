import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from qfe_infra.derivatives.study import run_study, save_study


@pytest.fixture(scope="module")
def study():
    return run_study()


def test_study_measures_and_independent_convergence_axes(study):
    summary = study.summary
    assert summary["passed"] and len(summary["checks"]) == 13 and all(summary["checks"].values())
    assert summary["models"]["P"]["drift"] == .08 and summary["models"]["Q"]["drift"] == .05
    assert summary["max_pde_parity_error"] < 1e-10
    cov = study.tables["covariance"]
    assert len(cov) == 36 and (cov.loc[cov.interval_a != cov.interval_b, "target"] == 0).all()
    assert set(study.tables["moments"].statistic) == {
        "P_mean", "P_variance", "Q_discounted", "Q_discounted_increment"}
    for kind, group in study.tables["finite_difference"].groupby("kind"):
        space = group[group.axis == "space"]
        assert space.time_steps.nunique() == 1 and space.log_width.nunique() == 1
        assert space.space_steps.tolist() == [80, 160, 320, 640]
        time = group[group.axis == "time"]
        assert time.space_steps.nunique() == 1 and time.log_width.nunique() == 1
        assert time.time_steps.tolist() == [8, 16, 32, 64]
        assert time.comparison.nunique() == 1 and time.comparison.iloc[0] != time.analytic.iloc[0]
        assert group[group.axis == "domain"].dx.iloc[0] == space.dx.iloc[-1]
        assert summary["prices"][kind]["finite_difference"] == space.price.iloc[-1]


def test_replicate_evidence_reconstructs_uncertainty_and_error(study):
    repeats = study.tables["replicates"]
    for row in study.tables["monte_carlo"].itertuples():
        sample = repeats[(repeats.kind == row.kind) & (repeats.paths == row.paths)]
        assert sample.seed.tolist() == study.summary["mc_seeds"]
        assert sample.seed.nunique() == 16 and sample.price.iloc[0] == row.price
        assert row.replicate_rmse == pytest.approx(np.sqrt(np.mean((sample.price-row.analytic)**2)))
        assert row.rms_se == pytest.approx(np.sqrt(np.mean(sample.se**2)))
        assert abs(row.error) < 5 * row.se


def test_study_cli_replay_and_unique_archive(study, tmp_path):
    cmd = [sys.executable, "examples/european_pricing.py", "--output-dir", str(tmp_path)]
    path = Path(subprocess.check_output(cmd, text=True).strip())
    assert path.name == "summary.json"
    assert json.loads(path.read_text()) == study.summary
    other = save_study(study, tmp_path)
    assert path.parent != other
    for name in study.tables:
        assert (path.parent / f"{name}.csv").read_bytes() == (other / f"{name}.csv").read_bytes()
    bad = subprocess.run(cmd + ["--seed", "-1"], text=True, capture_output=True)
    assert bad.returncode != 0 and "nonnegative seed" in bad.stderr
    assert len(list(tmp_path.iterdir())) == 2


def test_study_reports_a_failed_check_instead_of_silently_accepting(monkeypatch):
    from qfe_infra.derivatives import study as module
    monkeypatch.setattr(module, "finite_difference", lambda *a, **k: 1.)
    result = module.run_study()
    assert not result.summary["passed"] and not result.summary["checks"]["call_space"]
    assert result.summary["prices"]["call"]["time_order"] is None
    json.dumps(result.summary, allow_nan=False)


def test_reject_bool_seed():
    with pytest.raises(ValueError, match="seed"):
        run_study(seed=True)
