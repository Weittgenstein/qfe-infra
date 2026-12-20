import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq

pytest.importorskip("arch")
pytest.importorskip("linearmodels")
from qfe_infra.economics.julia_bridge import DEPOT
from qfe_infra.joint import policy


@pytest.fixture(scope="module")
def run():
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    return policy.policy_study()


@pytest.mark.parametrize("bad", [(1, .005), (-.1, .005), (.9, 0), (.9, np.inf), (.9,)])
def test_invalid_estimates(bad):
    with pytest.raises(ValueError):
        policy.tree_study(shock_parameters=bad)


def test_calibration_and_pricing_clock(run):
    summary, tables = run
    c, pricing = summary["calibration"], summary["pricing"]
    params = c["equilibrium"]["parameters"]
    assert params["cases"] == [dict(name="estimated", gamma=5., psi=1.5, rho=c["posterior"]["rho"])]
    assert params["sigma"] == c["posterior"]["sd"]
    assert len(tables["calibration"]) == 29
    sample = tables["sample"]
    assert pd.Timestamp(c["as_of"]) < sample.index[0]
    assert pricing["holdout"] == ["interaction"]
    assert (pricing["train"], pricing["test"]) == (240, 160)
    assert pricing["train_end"] == sample.index[239].isoformat()
    assert (tables["policies"].train_end == sample.index[239]).all()
    for name, rms in pricing["held_out_euler_rms"].items():
        kernel = tables["kernels"][name].iloc[240:]
        assert rms == pytest.approx(abs((kernel*sample.interaction.iloc[240:]).mean()))


def test_purchases_against_expected_utility_derivative(run):
    _, tables = run
    for (rule, state), row in tables["policies"].iterrows():
        if rule == "structural":
            branches = tables["branches"].reset_index().query("state == @state")
            prob = branches.probability.to_numpy()
            payoff = np.where(branches.next_state == 0, .9, 1.1)
            gross = payoff/(prob @ (branches.sdf.to_numpy()*payoff))
        else:
            prob = np.full(240, 1/240)
            gross = row.safe+tables["sample"].news.iloc[:240].to_numpy()
        assert row.forecast == pytest.approx(prob @ gross)
        marginal = gross-1.0001*row.safe

        def derivative(amount):
            return prob @ (marginal*(100*row.safe + amount*marginal)**-3)

        cap = 100/1.0001
        optimum = 0 if derivative(0) <= 0 else cap if derivative(cap) >= 0 else brentq(derivative, 0, cap)
        assert row.purchase == pytest.approx(optimum, abs=3e-5)
        assert row.cash == pytest.approx(100-row.purchase*1.0001)


def test_paired_settlement_and_welfare(run):
    summary, tables = run
    test = tables["sample"].iloc[240:]
    for rule, stats in summary["performance"].items():
        data = tables["accounts"].loc[rule]
        pd.testing.assert_index_equal(data.index, test.index)
        gross = test.safe+test.news
        terminal = (100-1.0001*data.purchase)*test.safe+data.purchase*gross
        np.testing.assert_allclose(terminal, data.terminal, atol=1e-11, rtol=0)
        assert stats["consumption_equivalent"] == pytest.approx(1/np.sqrt((1/terminal**2).mean()))
        assert stats["mean_shortfall"] == pytest.approx(np.maximum(101.5-terminal, 0).mean())
        assert stats["mae"] == pytest.approx((data.forecast-gross).abs().mean())
    s = summary["performance"]
    assert summary["mae_gap"]["mean"] == pytest.approx(s["structural"]["mae"]-s["empirical"]["mae"])


def test_last_realization_cannot_change_frozen_choices(run):
    _, tables = run
    test = tables["sample"].iloc[240:].copy()
    test.loc[test.index[-1], "news"] += .2
    _, updated, _ = policy.evaluate_policies(tables["policies"], test)
    original = tables["accounts"]
    pd.testing.assert_frame_equal(updated.loc[:, :"state"], original.loc[:, :"state"])
    for rule in ("structural", "empirical"):
        pd.testing.assert_frame_equal(updated.loc[rule].iloc[:-1], original.loc[rule].iloc[:-1])
        assert updated.loc[rule].error.iloc[-1] != original.loc[rule].error.iloc[-1]


def test_documented_score_reconstruction(run, tmp_path):
    from qfe_infra._reports import save_tables

    summary, tables = run
    folder = save_tables(tmp_path, {"policies": summary},
                         {"policies_" + key: frame for key, frame in tables.items()})
    guide = Path(__file__).resolve().parents[1] / "docs" / "research_evidence.md"
    text = guide.read_text(encoding="utf-8")
    code, = re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)
    script = tmp_path / "check_scores.py"
    script.write_text(code, encoding="utf-8")
    cmd = [sys.executable, "-I", str(script), str(folder / "summary.json")]
    output = subprocess.check_output(cmd, cwd=tmp_path, text=True)
    rows = [line.strip(" |").split(" | ")[1:] for line in text.splitlines()
            if line.startswith("| Synthetic | ")]
    assert len(rows) == 2
    assert output.splitlines() == [" ".join(row).lower() for row in rows]

    # A missing realization must not silently drop out of a mean.
    path = folder / "policies_sample.csv"
    sample = pd.read_csv(path)
    sample.loc[sample.index[-1], "interaction"] = np.nan
    sample.to_csv(path, index=False)
    result = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and "AssertionError" in result.stderr


@pytest.mark.parametrize("case", ["overlap", "duplicate", "rate", "fee"])
def test_invalid_policy_replay(run, case):
    _, tables = run
    rules = tables["policies"].copy()
    test = tables["sample"].iloc[240:].copy()
    if case == "overlap":
        test = tables["sample"].iloc[239:]
    elif case == "duplicate":
        test = pd.concat([test, test.iloc[-1:]])
    elif case == "rate":
        test.loc[test.index[-1], "safe"] += .001
    else:
        rules["fee"] += 1
    with pytest.raises(ValueError):
        policy.evaluate_policies(rules, test)


def test_premia_cli_without_julia(tmp_path):
    cmd = [sys.executable, "examples/joint_research.py", "--output-dir", str(tmp_path), "--study", "premia"]
    output = Path(subprocess.check_output(cmd, text=True, env=dict(os.environ, PATH="")).strip())
    assert set(json.loads(output.read_text())) == {"premia"}
    assert len(pd.read_csv(output.parent/"premia_options.csv")) == 402
    bad = subprocess.run(cmd+["--fred", "archive"], text=True, capture_output=True)
    assert bad.returncode == 2 and "--fred requires" in bad.stderr
