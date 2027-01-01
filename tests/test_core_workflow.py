"""Keep the required core check stable and verify that skipped tests fail it."""
import os
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree

import pytest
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


def test_core_exclusions_are_individual_existing_modules(tmp_path):
    run = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["core"]["steps"][-2]["run"]
    # Capture the actual arguments after Bash expands the list, without running pytest.
    shell = 'python() { printf "%s\\n" "$@"; }\n' + run
    args = subprocess.check_output(["bash", "-eu"], input=shell, text=True,
                                   env=dict(os.environ, RUNNER_TEMP=str(tmp_path))).splitlines()
    assert args[:5] == ["-m", "pytest", "-q", "tests", f"--junitxml={tmp_path}/core.xml"]
    assert all(arg.startswith("--ignore=") for arg in args[5:-1])
    ignored = [arg.removeprefix("--ignore=") for arg in args[5:-1]]
    assert args[-1] == "--deselect=tests/test_capabilities.py::test_installed_public_examples[hank]"
    assert len(ignored) == len(set(ignored))
    assert all(re.fullmatch(r"tests/test_\w+\.py", path) and (ROOT / path).is_file() for path in ignored)
    assert {"tests/test_datasets_postgres.py", "tests/test_ticks.py", "tests/test_hank.py"} <= set(ignored)
    for name in ("core_workflow", "backtest", "accounting", "macro", "econometrics_regression",
                 "asset_pricing", "risk", "qah", "qfe_infra", "lab_profiles", "lab_mcp"):
        path = f"tests/test_{name}.py"
        assert (ROOT / path).is_file() and path not in ignored


@pytest.mark.parametrize("body,pytest_code,guard_code", [
    ("assert True", 0, 0),
    ("assert False", 1, None),
    ('pytest.skip("missing dependency")', 0, 1),
])
def test_new_offline_module_is_discovered_and_gates_core(tmp_path, body, pytest_code, guard_code):
    steps = yaml.safe_load(WORKFLOW.read_bytes())["jobs"]["core"]["steps"]
    run, guard = (step["run"] for step in steps[-2:])
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_ticks.py").write_text('raise AssertionError("native test collected")')
    (tests / "test_new_contribution.py").write_text(f"import pytest\ndef test_added():\n    {body}\n")
    env = dict(os.environ, RUNNER_TEMP=str(tmp_path), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    env.pop("PYTEST_ADDOPTS", None)

    def execute(script):
        return subprocess.run(["bash", "-eu"], input=script, text=True, capture_output=True,
                              env=env, cwd=tmp_path)

    result = execute(run)
    assert result.returncode == pytest_code, result.stdout + result.stderr
    report = ElementTree.parse(tmp_path / "core.xml")
    assert [case.get("name") for case in report.iter("testcase")] == ["test_added"]
    if guard_code is not None:
        check = execute(guard)
        assert check.returncode == guard_code, check.stderr
