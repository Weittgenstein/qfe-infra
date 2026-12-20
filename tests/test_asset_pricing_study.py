from datetime import date
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from examples.asset_pricing import demo
from qfe_infra.asset_pricing import linear_sdf
from qfe_infra.asset_pricing.study import run_study, save_study
from qfe_infra.datasets.calendar import expected_sessions
from qfe_infra.datasets.export import export_snapshot


def test_study_preserves_holdout_and_truncates_at_as_of(tmp_path):
    r, f, z, _, days = demo()
    settings = dict(train_end=days[230], holdout=["S00"], window=60, states=z, as_of=days[299])
    first = run_study(r, f, **settings)
    r["S00"] *= -1
    r.iloc[300:] = f.iloc[300:] = z.iloc[300:] = np.nan
    second = run_study(r, f, **settings)
    pd.testing.assert_frame_equal(first.spanning.alphas, second.spanning.alphas)
    pd.testing.assert_series_equal(first.kernel.fit.params, second.kernel.fit.params)
    pd.testing.assert_frame_equal(first.pricing.prices, second.pricing.prices)
    assert first.euler_products.index[-1] == days[299]
    np.testing.assert_allclose(first.euler_products.S00, -second.euler_products.S00)
    assert first.euler_errors.loc["S00", "held_out"]
    assert first.summary["held_out_euler_rms"] == pytest.approx(abs(first.euler_products.S00.mean()))
    path = save_study(first, tmp_path)
    assert save_study(first, tmp_path) != path
    assert (path / "training_betas.csv").exists()
    assert (path / "evaluation_betas.csv").exists()
    assert len(pd.read_csv(path / "forecasts.csv")) == 69 * 16
    with pytest.raises(ValueError, match="benchmark"):
        run_study(r, f.rename(columns={"market": "S00"}), **settings)
    with pytest.raises(ValueError, match="constant"):
        linear_sdf(r.iloc[:50], f.iloc[:50].assign(market=.1))


def test_synthetic_cli_recovers_known_premia_and_rejects_bad_window(tmp_path):
    command = [sys.executable, "examples/asset_pricing.py", "--output-dir", str(tmp_path)]
    run = subprocess.run(command, text=True, capture_output=True, check=True)
    path = Path(run.stdout.strip())
    report = json.loads(path.read_text())
    assert report["source"]["kind"] == "synthetic"
    assert report["pricing_sessions"] == 714 and report["evaluation_sessions"] == 360
    assert report["j_test"]["df"] == 10
    conditional = pd.read_csv(path.parent / "conditional.csv", index_col=[0, 1])
    for key, truth in report["source"]["true_premia"].items():
        assert report["fama_macbeth"][key] == pytest.approx(truth, abs=.0005)
        assert report["sdf_risk_prices"][key] == pytest.approx(truth, abs=.0005)
        slope = conditional.loc[(key, "state"), "coefficient"]
        assert slope == pytest.approx(report["source"]["true_state_slopes"][key], abs=.0006)
    bad = subprocess.run(command + ["--window", "840"], text=True, capture_output=True)
    assert bad.returncode and "window" in bad.stderr
    assert len(list(tmp_path.iterdir())) == 1


def test_snapshot_cli_requires_cash_and_preserves_action_adjustment_and_split(tmp_path):
    start, end = date(2023, 1, 3), date(2023, 7, 31)
    days = sorted(expected_sessions("XNAS", start, end))
    split = int(.7 * (len(days) - 1))
    rng = np.random.default_rng(61)
    path = rng.normal(0, .01, (len(days), 3))
    path[:, 1:] += path[:, [0]]
    prices = 100 * np.cumprod(1 + path, axis=0)

    class Store:
        def query(self, **scope):
            rows = {}
            for j, symbol in enumerate(scope["tickers"]):
                rows[symbol] = []
                for i, day in enumerate(days):
                    event = j == 2 and i == split + 1
                    price = prices[i, j] / (2 if j == 2 and i > split else 1)
                    rows[symbol].append((day, price, price, price, price, 10, "id",
                                         "America/New_York", "USD", 2 if event else None,
                                         2 if event else None))
            return rows

    snap = export_snapshot(Store(), tmp_path, vendor="SYNTH", exchange="XNAS", tickers=list("ABC"),
                           start=start, end=end, include_actions=True)
    command = [sys.executable, "examples/asset_pricing.py", "--snapshot", str(snap),
               "--benchmark", "A", "--holdout", "C", "--moments-only",
               "--as-of", str(days[-4]), "--output-dir", str(tmp_path / "out")]
    missing = subprocess.run(command, text=True, capture_output=True)
    assert missing.returncode and "cash-return" in missing.stderr
    run = subprocess.run(command + ["--cash-return", ".0001"], text=True, capture_output=True, check=True)
    output = Path(run.stdout.strip())
    info = json.loads(output.read_text())
    assert info["train_sessions"] == split
    assert info["evaluation_sessions"] == len(days) - 4 - split
    assert info["source"]["panel"]["vendor"] == "SYNTH"
    assert info["window"] is None and info["j_test"] is None
    assert not (output.parent / "forecasts.csv").exists()
    params = pd.read_csv(output.parent / "sdf_parameters.csv").iloc[0]
    discount = 1 - (path[split+1, 0] - .0001 - params.factor_mean) * params.slope
    realized = path[split+1, 2] + 2 / prices[split, 2] - .0001
    products = pd.read_csv(output.parent / "euler_products.csv")
    assert products.C.iloc[0] == pytest.approx(discount * realized)
