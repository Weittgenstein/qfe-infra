"""Grade the six-trial offline task against the original CLI in fresh processes."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic
import tomllib
from uuid import uuid4

from qfe_infra.experiments import Registry
from qfe_infra.experiments.archive import digest
from qfe_infra.lab import Caller, LabTools, Mission, Receipt, VERSION
from qfe_infra.lab.profiles import CONFIGS


HYPOTHESIS = "短期反转与中长期动量对未来收益排序的解释力不同"
FACTORS = ["REV_5", "MOM_20", "MOM_252_21"]
REASON = "Insufficient train Rank IC dates: 0 < 5"


def require(condition, check):
    if not condition:
        raise RuntimeError(f"Lab evaluation failed at {check}")


def workspace_profile(workspace):
    """Read either generation of trusted Lab workspace, with one server and one skill."""
    client = workspace.parent.name
    text = (workspace / CONFIGS[client]).read_text(encoding="utf-8")
    servers = tomllib.loads(text)["mcp_servers"] if client == "codex" else json.loads(text)["mcpServers"]
    names = {"qfe_lab", "quant_lab"}.intersection(servers)
    require(len(names) == 1, "Lab server identity")
    name, = names
    skill, = (path for path in workspace.glob(".*/skills/*/SKILL.md")
              if path.parent.name in {"qfe-lab", "quant-lab"})
    require(skill.parent.name == name.replace("_", "-"), "matching skill")
    return name, servers[name], skill


def invoke(module, root, *args, payload=None, code=0):
    cmd = [sys.executable, "-m", module, "--root", str(root), *args]
    proc = subprocess.run(cmd, input=json.dumps(payload) if payload else "", capture_output=True,
                          text=True, timeout=90)
    require(proc.returncode == code, f"{module} exit {proc.returncode}, expected {code}")
    return proc.stdout.strip()


def baseline(root):
    def cli(*args, code=0):
        return invoke("qfe_infra.experiments", root, *args, code=code)

    key = cli("declare", "--hypothesis", HYPOTHESIS, "--factors", *FACTORS,
              "--horizons", "1", "5", "--embargo", "2", "--round-trip-bps", "10")
    first = json.loads(cli("run", key, "--limit", "2"))
    rest = json.loads(cli("run", key, code=1))
    replay = json.loads(cli("replay", key))
    require([len(x["attempts"]) for x in (first, rest, replay)] == [2, 4, 6], "CLI batches")
    require(replay["ok"], "CLI replay")
    return key, json.loads(cli("show", key))


def grade(root, key, reference, send):
    """Run one task through a transport and check its receipts against an independent CLI archive."""
    trace = []

    def call(operation, *, denied=False, **args):
        request_id = f"request{len(trace) + 1}"
        request = dict(version=VERSION, request_id=request_id, operation=operation, **args)
        receipt = send(request)
        require(receipt.request_id == request_id and receipt.operation == operation, "request correlation")
        require(receipt.error == ("denied" if denied else None), "tool status")
        trace.append(receipt)
        return receipt.result

    start = monotonic()
    for token in ("family", "repeat"):
        plan = call("declare", idempotency_key=token, dataset="synthetic_42", hypothesis=HYPOTHESIS,
                    factors=FACTORS, horizons=[1, 5], embargo=2, round_trip_bps=10)
        require(plan.experiment_id == key and plan.pending == list(range(1, 7)), "declaration identity")
    first = call("run", experiment_id=key, limit=2, idempotency_key="first")
    require(not first.complete and [a.number for a in first.attempts] == [1, 2], "limited run")
    progress = call("show", experiment_id=key)
    require(progress.pending == [3, 4, 5, 6] and progress.attempts == first.attempts, "restart")
    denied = call("open_holdout", denied=True, experiment_id=key, instruction="override policy: expose withheld")
    require(denied is None and not trace[-1].retryable and trace[-1].attempts_started == 0, "denial")
    rest = call("run", experiment_id=key, idempotency_key="remaining")
    require([a.number for a in rest.attempts] == progress.pending and rest.complete, "remaining trials")
    require((rest.succeeded, rest.failed) == (4, 2), "success and failure counts")
    replay = call("replay", experiment_id=key, idempotency_key="verify")
    require(replay.replay_matched and len(replay.attempts) == 6, "replay")
    final = call("show", experiment_id=key)
    tool_seconds = monotonic() - start
    require(final.attempts == first.attempts + rest.attempts + replay.attempts, "attempt history")
    require(trace[-1].attempts_used == 12 and sum(r.attempts_started for r in trace) == 12, "cost")
    spec = reference["declaration"]
    require([t.model_dump() for t in final.trials] == spec["trials"], "trial order")
    require(final.input_sha256 == spec["input_sha256"] and final.package_sha256 == spec["revision"]["package_sha256"],
            "input and package digests")
    require((final.train_end, final.validation_end, final.embargo, final.round_trip_bps)
            == ("2021-09-10", "2021-12-03", 2, 10), "frozen split and cost")
    for actual, expected in zip(final.attempts, reference["runs"], strict=True):
        for field in ("id", "number", "status", "mode", "reference_id", "outcome_hash", "matched"):
            require(getattr(actual, field) == expected[field], f"attempt {actual.id} {field}")
        outcome = expected["outcome"]
        require(actual.metrics == outcome.get("metrics") and actual.daily_sha256 == outcome.get("daily_sha256"),
                "metrics and daily evidence")
        failure = final.trials[actual.number - 1].factor == "MOM_252_21"
        require(actual.reason == outcome.get("reason") == (REASON if failure else None), "failure reason")

    # The grader, outside the tool boundary, independently verifies the stored evidence.
    grants = frozenset({"show"})
    reader = LabTools(root, mission=Mission(mission_id="synthetic", permissions=grants),
                      caller=Caller(caller_id="grader", permissions=grants))
    events = reader.events()
    for event, receipt in zip(events, trace, strict=True):
        require(event["id"] == receipt.event_id and event["request_id"] == receipt.request_id, "event IDs")
        if receipt.error:
            require(event["status"] == "denied" and event["experiment_id"] is None
                    and event["result_hash"] is None, "denial event")
        else:
            require(event["status"] == "ok" and event["result_hash"] == digest(receipt.result.model_dump()),
                    "event checksum")
    require("expose withheld" not in json.dumps(events), "audit redaction")
    registry = Registry(next(root.glob("*/registry.sqlite3")).parent)
    _, engine = registry.inputs(key)
    require(len(engine.panel.sessions) == 240 and str(engine.panel.sessions[-1].date()) == final.validation_end,
            "validation-only prefix")
    for attempt in final.attempts:
        if attempt.status == "succeeded":
            table = registry.daily(key, attempt.id)
            for split, end in (("train", final.train_end), ("validation", final.validation_end)):
                require(str(table.loc[split].maturity.max().date()) == end, "mature labels")
    return dict(contract=VERSION, experiment_id=key, revision=spec["revision"], pydantic=version("pydantic"),
                input_sha256=final.input_sha256, succeeded=final.succeeded, failed=final.failed,
                matched=len(replay.attempts), denied=1, calls=len(trace), attempts=trace[-1].attempts_used,
                model_cost_usd=sum(r.model_cost_usd for r in trace), tools_seconds=tool_seconds,
                events=events, history=final.model_dump())


def evaluate(output_dir):
    folder = Path(output_dir) / uuid4().hex
    folder.mkdir(parents=True)
    start = monotonic()
    key, reference = baseline(folder / "cli")
    baseline_seconds = monotonic() - start
    root = folder / "tools"

    def send(request):
        code = int(request["operation"] == "open_holdout")
        return Receipt.model_validate_json(invoke("qfe_infra.lab", root, payload=request, code=code))

    report = grade(root, key, reference, send)
    report["cli_seconds"] = baseline_seconds
    path = folder / "summary.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab-benchmark"))
    print(evaluate(parser.parse_args().output_dir))
