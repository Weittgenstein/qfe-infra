from datetime import date
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from qfe_infra.datasets.calendar import expected_sessions
from qfe_infra.datasets.export import export_snapshot
from qfe_infra.experiments import Registry


def cli(root, *args, code=0):
    run = subprocess.run([sys.executable, "-m", "qfe_infra.experiments", "--root", str(root), *args],
                         capture_output=True, text=True)
    assert run.returncode == code, run.stderr or run.stdout
    return run.stdout.strip()


def test_cli_restarts_reproduce_full_grid_including_failed_trials(tmp_path):
    args = ["declare", "--hypothesis", "Compare past and future returns", "--seed", "7",
            "--factors", "MOM_20", "MOM_252_21", "--horizons", "1", "5"]
    key = cli(tmp_path, *args)
    assert len(key) == 64 and key == cli(tmp_path, *args)
    records = json.loads(cli(tmp_path, "list"))
    assert len(records) == 1 and records[0]["trials"] == 4
    initial = json.loads(cli(tmp_path, "run", key, "--limit", "2"))
    assert [r["number"] for r in initial["attempts"]] == [1, 2]
    rest = json.loads(cli(tmp_path, "run", key, code=1))
    assert not rest["ok"] and [r["number"] for r in rest["attempts"]] == [3, 4]
    checked = json.loads(cli(tmp_path, "replay", key))
    assert checked["ok"] and all(r["matched"] for r in checked["attempts"])
    assert [r["status"] for r in checked["attempts"]] == ["succeeded"] * 2 + ["failed"] * 2
    path = Path(cli(tmp_path, "export", key))
    summary = json.loads(path.read_text())
    assert summary["declaration"]["source_kind"] == "synthetic"
    assert summary["declaration"]["data_seed"] == 7
    assert summary["runs"] == json.loads(cli(tmp_path, "show", key))["runs"]
    assert len(summary["runs"]) == 8


def test_snapshot_can_be_moved_before_first_run(tmp_path):
    class Store:
        def query(self, **scope):
            days = sorted(expected_sessions("XNAS", scope["start"], scope["end"]))
            rng = np.random.default_rng(81)
            return {symbol: [(day, p, p, p, p, 10, "id", "America/New_York", "USD", None, None)
                             for day, p in zip(days, 50 + np.cumsum(rng.normal(size=len(days))))]
                    for symbol in scope["tickers"]}

    snap = export_snapshot(Store(), tmp_path, vendor="SYNTH", exchange="XNAS",
                           tickers=["B", "C", "A"], start=date(2023, 1, 3), end=date(2023, 7, 31),
                           include_actions=True)
    root = tmp_path / "registry"
    key = cli(root, "declare", "--snapshot", str(snap), "--hypothesis", "Momentum and reversal")
    snap.rename(tmp_path / "archived")
    registry = Registry(root)
    spec = registry.describe(key)
    assert spec["symbols"] == ["B", "C", "A"] and spec["source_kind"] == "snapshot"
    assert spec["data_seed"] is None and spec["source"]["vendor"] == "SYNTH"
    runs = registry.run(key)
    assert all(r["status"] == "succeeded" for r in runs)
    assert all(r["matched"] for r in registry.replay(key))
    daily = registry.daily(key, runs[0]["id"])
    assert daily.maturity.max() == pd.Timestamp(spec["split"]["validation_end"], tz="UTC")


def test_cli_declares_named_expression(tmp_path):
    key = cli(tmp_path, "declare", "--hypothesis", "Expression", "--expression", "X=ts_std(returns,5)")
    assert list(Registry(tmp_path).describe(key)["definitions"]) == ["X"]
    assert json.loads(cli(tmp_path, "run", key))["ok"]
    cli(tmp_path, "declare", "--hypothesis", "Bad", "--expression", "X=delay(close,-2)", code=2)
