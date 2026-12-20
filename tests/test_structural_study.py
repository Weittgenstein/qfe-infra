from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from qfe_infra.datasets.macro import Observation
from qfe_infra.economics import structural_study as study
from qfe_infra.economics.julia_bridge import DEPOT
from qfe_infra.economics.study import END, TARGET, UNITS, archived_gdp


def history():
    values = np.random.default_rng(610).normal(2, 2, 21)
    rows = []
    for i, value in enumerate(values):
        q = study.FIRST+i
        clock = (q+1).start_time.tz_localize("UTC")+pd.Timedelta(days=25)
        rows.append(Observation(TARGET, q.start_time.date(), value, UNITS[TARGET], clock,
                                clock, "2026-01-01T00:00Z", "original", "synthetic"))
    return rows


def need_julia():
    if not shutil.which("julia") or not (DEPOT / "packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")


@pytest.fixture(scope="module")
def results():
    need_julia()
    return study.vintage_study(history(), {"kind": "synthetic"})


def test_freeze_ar_and_pair_outcomes(results):
    report, tables = results
    releases, forecasts, scores = (tables[k] for k in ("releases", "forecasts", "scores"))
    assert len(forecasts) == 10 and len(scores) == 9 and len(tables["posteriors"]) == 20
    assert "actual" not in forecasts and "known" not in forecasts
    assert (scores.as_of < scores.known).all()
    x = np.array([r.value for r in history()])
    slope, intercept = np.polyfit(x[:11], x[1:12], 1)
    np.testing.assert_allclose(forecasts.baseline, intercept+slope*x[11:])
    np.testing.assert_allclose(forecasts.expanding_mean, x.cumsum()[11:]/np.arange(12, 22))
    np.testing.assert_allclose(scores.actual, x[12:])
    np.testing.assert_allclose(100*np.expm1(releases.log_growth/100), x)
    assert forecasts.as_of.tolist() == releases.known.tolist()[11:]
    assert forecasts.prefix_sha256.tolist() == releases.prefix_sha256.tolist()[11:]
    assert (forecasts.p05 > -100).all() and (forecasts.p05 < forecasts.p95).all()
    metrics = report["metrics"]
    assert metrics["unscored"] == 1 and metrics["n"] == 9
    assert metrics["mae_gap"]["mean"] == pytest.approx(
        (scores.forecast-scores.actual).abs().mean()-(scores.baseline-scores.actual).abs().mean())


def test_future_revisions_expiry_and_truncated_replay(results):
    rows = history()
    # Later releases can include withdrawals, revisions and completely different outcomes.
    rows[0] = replace(rows[0], valid_until=rows[1].known)
    rows.extend([replace(rows[0], value=99., available=rows[1].known, revision="new", valid_until=None),
                 replace(rows[3], value=None, available=rows[15].known, revision="withdrawn")])
    rows[17] = replace(rows[17], value=20)
    cutoff = rows[16].known
    _, prefix = study.vintage_study(rows[::-1], {"kind": "synthetic"}, as_of=cutoff)
    for name in ("forecasts", "posteriors", "scores"):
        pd.testing.assert_frame_equal(prefix[name], results[1][name].iloc[:len(prefix[name])], check_exact=True)
    _, full = study.vintage_study(rows, {"kind": "synthetic"})
    f, expected = full["forecasts"], results[1]["forecasts"]
    pd.testing.assert_frame_equal(f.iloc[:6], expected.iloc[:6], check_exact=True)
    assert f.forecast.iloc[6] != expected.forecast.iloc[6]
    assert full["scores"].actual.iloc[5] == 20


def test_later_clock_and_first_nonmissing_numeric():
    rows = history()
    row = rows[12]
    clock = row.known + pd.Timedelta(days=2)
    rows[12] = replace(row, value=None)
    rows.append(replace(row, available=row.known+pd.Timedelta(days=1), release=clock, revision="numeric"))
    earlier = study._releases(rows, clock-pd.Timedelta(seconds=1))
    assert len(earlier) == 12
    later = study._releases(rows, clock)
    assert len(later) == 13 and later.revision.iloc[-1] == "numeric"
    assert later.known.iloc[-1] == clock


@pytest.mark.parametrize("case", ["gap", "short", "unit", "date", "series", "simultaneous",
                                   "duplicate", "timing", "growth", "cutoff"])
def test_refuse_invalid_archive_before_julia(case):
    rows = history()
    if case == "gap":
        del rows[10]
    elif case == "short":
        rows = rows[:11]
    elif case == "duplicate":
        rows += [rows[0]]
    elif case != "cutoff":
        changes = dict(unit=dict(unit="index"), date=dict(period=rows[1].period.replace(day=3)),
                       series=dict(series="INDPRO"), simultaneous=dict(available=rows[2].known),
                       timing=dict(available=rows[0].known, release=None), growth=dict(value=-100))
        rows[1] = replace(rows[1], **changes[case])
    with pytest.raises(ValueError):
        study.vintage_study(rows, {}, as_of="2025-04-01T00:00Z" if case == "cutoff" else END,
                            julia="unavailable")


def test_offline_archive_cli(tmp_path):
    need_julia()
    data = [dict(date=str(r.period), realtime_start=str(r.known.date()), realtime_end="2025-03-31",
                 value=str(r.value)) for r in history()]
    raw = json.dumps(dict(output_type=1, observations=data, count=len(data))).encode()
    params = dict(series_id=TARGET, observation_start="2014-07-01", observation_end="2024-12-31",
                  realtime_start="2014-07-01", realtime_end="2025-03-31")
    meta = dict(provider="fred", sha256=sha256(raw).hexdigest(), ingested_at="2026-01-01T00:00Z",
                params=params)
    (tmp_path/"manifest.json").write_text(json.dumps(meta))
    (tmp_path/"response.json").write_bytes(raw)
    args = [sys.executable, "examples/structural_estimation.py", "--fred", str(tmp_path),
            "--as-of", "2017-08-15T00:00Z", "--output-dir", str(tmp_path/"reports")]
    call = subprocess.run(args, capture_output=True, text=True, check=True)
    path = Path(call.stdout.strip())
    summary = json.loads(path.read_text())
    assert summary["metrics"] == {"unscored": 1, "n": 0}
    assert summary["source"]["archives"][TARGET]["sha256"] == meta["sha256"]
    assert len(pd.read_csv(path.parent/"forecasts.csv")) == 1
    (tmp_path/"response.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance"):
        archived_gdp([tmp_path], growth_only=True)
