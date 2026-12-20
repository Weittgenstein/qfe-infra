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

from qfe_infra.economics import empirical_validation as study
from qfe_infra.economics.julia_bridge import DEPOT, _encode


def need_julia():
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")


@pytest.fixture(scope="module")
def solution():
    need_julia()
    return study.rbc_systems(study.RBC.rhos)


@pytest.fixture
def replay(monkeypatch, solution):
    monkeypatch.setattr(study, "rbc_systems", lambda rhos: solution)
    return study.empirical_validation_study


@pytest.fixture(scope="module")
def result(solution):
    rows, source = study.synthetic_archive()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study, "rbc_systems", lambda rhos: solution)
        return study.empirical_validation_study(rows, source)


def test_freeze_precedes_first_origin_and_both_score_clocks(result):
    report, tables = result
    f, r = tables["forecasts"], tables["releases"]
    freeze = report["freeze"].copy()
    signature = freeze.pop("sha256")
    assert sha256(_encode(freeze)).hexdigest() == signature
    assert f.freeze_sha256.eq(signature).all()
    assert freeze["through"] == "2018Q2"
    assert pd.Timestamp(freeze["frozen_at"]) == r.known.iloc[15] < f.as_of.min()
    assert freeze["prefix_sha256"] == r.prefix_sha256.iloc[15]
    assert f.index.equals(pd.period_range("2018Q4", "2024Q4", freq="Q"))
    assert f.through.tolist() == list(f.index-1)
    assert f.as_of.tolist() == r.known.iloc[16:-1].tolist()
    assert f.prefix_sha256.tolist() == r.prefix_sha256.iloc[16:-1].tolist()
    assert not {"actual", "known", "loss_at", "revision", "oracle"} & set(f)
    slope, intercept = np.polyfit(r.value.iloc[:15], r.value.iloc[1:16], 1)
    np.testing.assert_allclose(f.ar, intercept+slope*r.value.iloc[16:-1])
    for name in ("scores", "revisions"):
        scores = tables[name]
        pd.testing.assert_frame_equal(scores[f.columns], f)
        assert ((scores.as_of < scores.known) & (scores.known <= scores.loss_at)).all()
        if name == "scores":
            assert scores.known.equals(scores.loss_at)
            np.testing.assert_array_equal(scores.actual, r.value.iloc[17:])
        else:
            assert scores.loss_at.eq(pd.Timestamp(study.END)).all()
            assert scores.revision.eq("revised").all()


def test_frozen_mixtures_match_reference_ce6_filter_at_every_origin(result, solution):
    report, tables = result
    systems = solution[1]
    y = tables["releases"].log_growth.to_numpy()[:-1]
    weights, f = tables["weights"], tables["forecasts"]
    assert sha256(weights.to_numpy(dtype="<f8").tobytes()).hexdigest() == report["freeze"]["weights_sha256"]
    np.testing.assert_allclose(weights.sum(), 1.)
    components = []
    for system in systems:
        for sd in study.RBC.sds:
            kf = system.filter(y, sd)
            h = system.design
            m = system.drift+h @ kf.predicted_state[:, 17:]
            v = system.noise_sd**2+np.einsum("i,ijt,j->t", h, kf.predicted_state_cov[:, :, 17:], h)
            components.append(100*np.expm1(m/100+v/20000))
    np.testing.assert_allclose(weights.to_numpy().T @ np.array(components),
                               f[["rbc", "regularized"]].to_numpy().T, atol=1e-10, rtol=0)
    assert report["checks"]["filter_error"] < study.TOL


def test_conditional_identification_and_free_noise_counterexample(result):
    report, tables = result
    profile = tables["profile"]
    d = report["identification"]
    assert d["dense_error"] < study.TOL
    assert d["rho_count"] == (profile["drop"] <= 2).sum()
    assert profile.log_likelihood.idxmax() == report["posteriors"]["flat"]["mle_rho"]
    for prior in study.PRIORS:
        np.testing.assert_allclose(tables["weights"][prior].groupby(level=0).sum(), profile[prior+"_mass"])
    original, alternative = d["anchor"], d["alternative"]
    assert d["fixed_rank"] == d["free_rank"] == 2 < len(d["jacobian"][0])
    assert original["rho"] != alternative["rho"] and original["noise"] != alternative["noise"]
    np.testing.assert_allclose(original["moments"][:2], alternative["moments"][:2])
    assert abs(original["moments"][2]-alternative["moments"][2]) > .1


def test_action_corners_no_action_and_independent_brute_force():
    growth = np.array([-5., .4, 1.95, 2., 2.07, 2.8, 12.])
    action, cost, error = study._choose(growth, study.POLICY)
    grid = np.arange(-1000, 1001)/1000
    payoff = (growth[:, None]-2)*grid-grid**2-.1*abs(grid)
    np.testing.assert_allclose(action, grid[payoff.argmax(axis=1)])
    np.testing.assert_allclose(action*(growth-2)-cost, payoff.max(axis=1))
    assert error < 1e-10
    with pytest.raises(ValueError, match="decision"):
        study._choose(np.array([np.nan]), study.POLICY)


def test_utility_and_joint_paired_block_calendar(result):
    report, tables = result
    for table, key in (("scores", "primary"), ("revisions", "latest_visible_stress")):
        s = tables[table]
        m = report[key]
        assert len(s) == m["n"] == 25 and m["pending"] == 0
        for name in study.MODELS:
            x = s[name+"_action"]
            net = x*(s.actual-2)-x*x-.1*abs(x)
            np.testing.assert_allclose(s[name+"_net"], net)
            assert m["welfare"][name]["net"] == pytest.approx(net.mean())
            assert m["fit"][name]["mae"] == pytest.approx(abs(s[name]-s.actual).mean())
            assert np.all(s.oracle >= net-1e-12)
        pairs = np.column_stack([abs(s.rbc-s.actual)-abs(s.ar-s.actual), s.rbc_net-s.ar_net])
        starts = np.random.default_rng(1402).integers(25, size=(2000, 7))
        sample = (starts[:, :, None]+np.arange(4)).reshape(2000, -1)[:, :25] % 25
        bounds = np.quantile(pairs[sample].mean(axis=1), [.025, .975], axis=0)
        for i, gap in enumerate([m["fit"]["mae_gap"], m["welfare"]["net_gap"]]):
            np.testing.assert_allclose(bounds[:, i], [gap["lower"], gap["upper"]])


def test_revisions_and_later_changes_cannot_rewrite_first_scores(replay, result):
    rows, source = study.synthetic_archive()
    original, tables = result
    rows[1] = replace(rows[1], value=100.)
    rows[35] = replace(rows[35], value=55.)
    rows[52] = replace(rows[52], value=-25.)
    # Earlier history must ignore the future replacement, even on an unsorted archive.
    rows.append(replace(rows[35], available="2026-02-01T00:00Z", value=-40., revision="future"))
    changed, after = replay(rows[::-1], source)
    assert changed["freeze"] == original["freeze"]
    for name, size in (("forecasts", 10), ("scores", 9)):
        pd.testing.assert_frame_equal(after[name].iloc[:size], tables[name].iloc[:size], check_exact=True)
    assert after["revisions"].actual.iloc[0] == 55.
    assert after["scores"].actual.iloc[9] == -25.
    assert after["forecasts"].rbc.iloc[10] != tables["forecasts"].rbc.iloc[10]
    earlier, prefix = replay(rows, source, as_of=rows[50].known)
    assert earlier["primary"]["pending"] == 1 and earlier["primary"]["n"] == 9
    for key in ("weights", "profile", "forecasts", "scores", "releases"):
        pd.testing.assert_frame_equal(prefix[key], tables[key].iloc[:len(prefix[key])], check_exact=True)


def test_missing_latest_never_removes_primary_dates(replay, result):
    rows, source = study.synthetic_archive()
    rows[35] = replace(rows[35], value=None)
    del rows[37]  # The preceding numeric vintage has already expired.
    summary, tables = replay(rows, source)
    assert summary["latest_visible_stress"] == dict(n=0, missing=2, expected=25, status="incomplete")
    assert tables["revisions"].status.iloc[:2].tolist() == ["withdrawn", "absent"]
    assert summary["primary"] == result[0]["primary"]
    pd.testing.assert_frame_equal(tables["scores"], result[1]["scores"], check_exact=True)


def test_mismatched_realizations_and_clock_are_rejected(result):
    summary, tables = result
    f = tables["forecasts"]
    labels = tables["scores"][["actual", "known", "loss_at"]]
    for corrupted in (labels.iloc[1:], labels.iloc[:-2], labels.iloc[::-1]):
        with pytest.raises(ValueError, match="calendar"):
            study._score(f, corrupted, summary["freeze"])
    with pytest.raises(ValueError, match="clock"):
        study._score(f, labels.assign(known=f.as_of), summary["freeze"])
    with pytest.raises(ValueError, match="calendar"):
        study._score(f.assign(freeze_sha256="changed"), labels, summary["freeze"])


@pytest.mark.parametrize("fault", ["short", "gap", "duplicate", "unit", "backfill", "cutoff"])
def test_bad_archive_fails_before_julia(fault):
    rows, source = study.synthetic_archive()
    if fault == "short":
        rows = rows[:32]
    elif fault == "gap":
        del rows[12:14]
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "unit":
        rows[1] = replace(rows[1], unit="index")
    elif fault == "backfill":
        stamp = rows[2].known
        rows[0] = replace(rows[0], available=stamp, release=stamp, valid_until=None)
        del rows[1]
    cutoff = "2025-04-01T00:00Z" if fault == "cutoff" else study.END
    with pytest.raises(ValueError):
        study.empirical_validation_study(rows, source, as_of=cutoff, julia="absent")


def test_local_archive_cli_keeps_open_forecast(tmp_path):
    need_julia()
    rows, _ = study.synthetic_archive()
    observations = [dict(date=str(r.period), realtime_start=str(r.known.date()),
                         realtime_end="2025-03-31", value=str(r.value)) for r in rows[::2]]
    data = json.dumps(dict(observations=observations, output_type=1, count=len(observations))).encode()
    params = dict(series_id=study.TARGET, observation_start="2014-07-01", observation_end="2024-12-31",
                  realtime_start="2014-07-01", realtime_end="2025-03-31")
    meta = dict(provider="fred", sha256=sha256(data).hexdigest(), ingested_at="2026-01-01T00:00Z",
                params=params)
    (tmp_path/"manifest.json").write_text(json.dumps(meta))
    (tmp_path/"response.json").write_bytes(data)
    args = [sys.executable, "-m", "examples.empirical_validation", "--fred", str(tmp_path),
            "--as-of", "2018-11-15T00:00Z", "--output-dir", str(tmp_path/"out")]
    call = subprocess.run(args, capture_output=True, text=True, check=True)
    path = Path(call.stdout.strip())
    summary = json.loads(path.read_text())
    assert summary["source"]["archives"][study.TARGET]["sha256"] == meta["sha256"]
    assert summary["primary"] == dict(n=0, pending=1)
    assert len(pd.read_csv(path.parent/"forecasts.csv")) == 1
    assert pd.read_csv(path.parent/"scores.csv").empty
