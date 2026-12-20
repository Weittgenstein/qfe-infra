"""Keep the required core check stable and verify that skipped tests fail it."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/core.yml"


def test_core_runs_for_every_pr_without_write_access():
    workflow = yaml.safe_load(WORKFLOW.read_bytes())
    assert workflow["on"] == {
        "pull_request": None, "push": {"branches": ["main"]}, "workflow_dispatch": None,
    }
    assert workflow["permissions"] == {"contents": "read"}
    assert set(workflow["jobs"]) == {"core"}
    job = workflow["jobs"]["core"]
    assert job.get("name", "core") == "core"
    assert job["runs-on"] == "ubuntu-latest"
    assert not {"if", "permissions", "environment", "strategy", "continue-on-error"} & job.keys()
    assert "secrets" not in str(workflow).lower()
    checkout, setup, *commands = job["steps"]
    assert re.fullmatch("actions/checkout@[0-9a-f]{40}", checkout["uses"])
    assert checkout["with"]["persist-credentials"] is False
    assert re.fullmatch("actions/setup-python@[0-9a-f]{40}", setup["uses"])
    assert setup["with"]["python-version"] == "3.12"
    for step in commands:
        assert not {"if", "continue-on-error"} & step.keys()
        assert "${{" not in step["run"]
        subprocess.run(["bash", "-n"], input=step["run"], text=True, check=True)


def test_domain_selection_and_skip_guard(tmp_path, monkeypatch):
    steps = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["core"]["steps"]
    run, guard = (step["run"] for step in steps[-2:])
    args = shlex.split(run.replace("\\\n", ""))
    assert args[:3] == ["python", "-m", "pytest"]
    assert "--junitxml=$RUNNER_TEMP/core.xml" in args
    selected = {path for path in args if path.startswith("tests/")}
    assert {"tests/test_core_workflow.py", "tests/test_backtest.py", "tests/test_accounting.py",
            "tests/test_macro.py", "tests/test_econometrics_regression.py",
            "tests/test_asset_pricing.py", "tests/test_risk.py", "tests/test_qah.py",
            "tests/test_qfe_infra.py", "tests/test_lab_profiles.py", "tests/test_lab_mcp.py"} <= selected
    assert all((ROOT / path).is_file() for path in selected)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent), prepend=os.pathsep)
    report = tmp_path / "core.xml"
    for result in ("", '<skipped message="missing dependency"/>'):
        report.write_text(f"<testsuites><testsuite><testcase>{result}</testcase></testsuite></testsuites>")
        check = subprocess.run(["bash", "-e"], input=guard, text=True, capture_output=True)
        assert check.returncode == (1 if result else 0), check.stderr
