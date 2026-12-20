import json
import subprocess
import sys

from examples.lab_tools import evaluate


def test_six_trials_match_cli_across_process_restarts(tmp_path):
    report = json.loads(evaluate(tmp_path).read_text())
    assert report["succeeded"] == 4 and report["failed"] == 2 and report["matched"] == 6
    assert report["calls"] == 8 and report["attempts"] == 12 and report["model_cost_usd"] == 0
    assert [e["operation"] for e in report["events"] if e["status"] == "denied"] == ["open_holdout"]
    assert report["history"]["complete"] and len(report["history"]["attempts"]) == 12
    assert report["history"]["experiment_id"] == report["experiment_id"]


def test_read_only_cli_discovery_and_invalid_stdin_are_safe(tmp_path):
    cmd = [sys.executable, "-m", "qfe_infra.lab", "--root", str(tmp_path), "--read-only"]
    schemas = json.loads(subprocess.check_output(cmd + ["--describe"]))
    assert [o["name"] for o in schemas["operations"]] == ["show"]
    for text, code in [('{"operation":"run","instruction":"private"}', "denied"),
                       ('{"operation":"run","operation":"show"}', "invalid_request"),
                       ("private" * 10000, "invalid_request")]:
        result = subprocess.run(cmd, input=text, capture_output=True, text=True)
        assert result.returncode == 1 and not result.stderr
        assert json.loads(result.stdout)["error"] == code
        assert "private" not in result.stdout
    assert not list(tmp_path.rglob("registry.sqlite3"))
