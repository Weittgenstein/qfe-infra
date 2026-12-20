import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from qfe_infra.economics.study import UNITS, _metrics, archived_gdp


def test_archive_identity_coverage_and_integrity(tmp_path):
    paths = []
    for series in UNITS:
        path = tmp_path / series
        path.mkdir()
        paths.append(path)
        raw = json.dumps(dict(output_type=1, count=1, observations=[
            dict(date="2015-01-01", value="5", realtime_start="2015-05-01", realtime_end="2015-05-31")
        ])).encode()
        meta = dict(provider="fred", sha256=sha256(raw).hexdigest(), ingested_at="2026-01-01T00:00Z",
                    params=dict(series_id=series, observation_start="2014-01-01",
                                observation_end="2024-12-31", realtime_start="2014-01-01",
                                realtime_end="2025-03-31"))
        (path / "manifest.json").write_text(json.dumps(meta))
        (path / "response.json").write_bytes(raw)
    rows, source = archived_gdp(paths)
    assert source["kind"] == "offline_fred"
    assert {r.series: r.unit for r in rows} == UNITS
    for bad in (paths[:-1], [paths[0]] * 3):
        with pytest.raises(ValueError):
            archived_gdp(bad)
    with pytest.raises(ValueError, match="window"):
        archived_gdp(paths, "2025-04-01T00:00Z")
    (path / "response.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance"):
        archived_gdp(paths)


def test_study_cli_scores_only_mature_pairs(tmp_path):
    args = [sys.executable, "examples/nowcast.py", "--output-dir", str(tmp_path), "--as-of"]
    run = subprocess.run(args + ["2019-04-20T00:00Z"], capture_output=True, text=True, check=True)
    path = Path(run.stdout.strip())
    report = json.loads(path.read_text())
    assert report["source"]["kind"] == "synthetic" and report["unscored"] > 0
    scores = pd.read_csv(path.parent / "scores.csv")
    forecasts = pd.read_csv(path.parent / "forecasts.csv")
    training = pd.read_csv(path.parent / "training.csv")
    assert len(training.groupby("as_of")) == len(forecasts)
    np.testing.assert_allclose(training.groupby("as_of").value.mean(), forecasts.baseline)
    assert "actual" not in forecasts and len(forecasts) == report["forecasts"]
    last = scores.groupby("quarter").tail(1)
    assert report["last_per_quarter"]["n"] == len(last) == 6
    gap = last.error.abs() - last.baseline_error.abs()
    assert gap.mean() == pytest.approx(report["last_mae_gap"]["mean"])
    assert np.sqrt((scores.error**2).mean()) == pytest.approx(report["all_updates"]["rmse"])
    bad = subprocess.run(args + ["2017-05-01T00:00Z"], capture_output=True, text=True)
    assert bad.returncode and "mature" in bad.stderr
    assert len(list(tmp_path.iterdir())) == 1


def test_floor_is_reported_separately_from_raw_loss():
    scores = pd.DataFrame(dict(actual=[-30.], forecast=[-150.], error=[-120.], baseline_error=[20.]))
    summary = _metrics(scores)
    assert summary["below_floor"] == 1
    assert summary["mae"] == 120 and summary["floor_mae"] == 70
