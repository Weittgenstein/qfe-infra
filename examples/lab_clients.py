"""Grade generated profiles via the MCP SDK and optionally a real offline Codex App Server."""
import argparse
from contextlib import asynccontextmanager, ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
from time import monotonic
from uuid import uuid4

from anyio.from_thread import start_blocking_portal
from mcp import Client, StdioServerParameters

from examples.lab_tools import baseline, grade, require, workspace_profile
from qfe_infra.lab import Receipt
from qfe_infra.lab.profiles import CONFIGS, prepare


TOOLS = ["lab_declare", "lab_replay", "lab_run", "lab_show"]


@asynccontextmanager
async def sdk(workspace):
    identity, server, skill = workspace_profile(workspace)
    params = StdioServerParameters(command=server["command"], args=server["args"], cwd=workspace)
    async with Client(params, read_timeout_seconds=45) as session:
        require(session.server_info and session.server_info.name == identity, "MCP server identity")
        tools = sorted(t.name for t in (await session.list_tools()).tools)

        async def call(name, args):
            result = await session.call_tool(name, args)
            return result.is_error, result.structured_content, result.content[0].text

        yield call, dict(version=version("mcp"), protocol=session.protocol_version, tools=tools,
                         server=identity, skill=skill.parent.name)


def verify(workspace, key, reference, connect):
    launcher = workspace / "lab"
    catalog = json.loads(subprocess.check_output([launcher, "--describe"], timeout=15))
    require(sorted("lab_" + o["name"] for o in catalog["operations"]) == TOOLS, "CLI discovery")
    _, _, skill = workspace_profile(workspace)
    plan = json.loads(skill.read_text().split("```json\n")[1].split("\n```")[0])
    sessions = []
    client = workspace.parent.name
    with start_blocking_portal() as portal, ExitStack() as stack:
        call = None

        def send(request):
            nonlocal call
            args = dict(request)
            name = "lab_" + args.pop("operation")
            args.pop("version")
            if not sessions:
                require({**plan, "request_id": args["request_id"]} == args, "skill declaration")
            if connect is sdk and name == "lab_declare" and sessions:
                # Cross-check that the generated CLI and MCP client share the same mission.
                raw = subprocess.check_output([launcher], input=json.dumps(request).encode(), timeout=45)
                return Receipt.model_validate_json(raw)
            if call is None:
                call, evidence = stack.enter_context(portal.wrap_async_context_manager(connect(workspace)))
                require(evidence["tools"] == TOOLS, "MCP discovery")
                sessions.append(evidence)
            error, data, text = portal.call(call, name, args)
            require(data == json.loads(text), "MCP representations")
            receipt = Receipt.model_validate(data)
            require(error == (receipt.status == "error") and receipt.caller_id == client, "MCP receipt")
            if name == "lab_run" and args.get("limit") == 2:
                stack.close()
                call = None
            return receipt

        report = grade(workspace.parent / "state", key, reference, send)
    require(len(sessions) == 2, "transport restart")
    report.update(profile=client, transport=connect.__name__, sessions=sessions)
    return report


def evaluate(output_dir, *, with_codex=False):
    folder = Path(output_dir) / uuid4().hex
    folder.mkdir(parents=True)
    start = monotonic()
    key, reference = baseline(folder / "cli")
    summary = dict(cli_seconds=monotonic() - start, available={c: bool(shutil.which(c)) for c in CONFIGS},
                   model_calls=0, runs=[])
    paths = [(client, sdk) for client in CONFIGS]
    if with_codex:
        from examples.lab_codex import codex
        paths.append(("codex", codex))
    for client, connect in paths:
        workspace = prepare(folder / connect.__name__, client)
        report = verify(workspace, key, reference, connect)
        summary["runs"].append(report)
    path = folder / "summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lab-clients"))
    parser.add_argument("--with-codex", action="store_true", help="Also test the installed Codex with bubblewrap")
    args = parser.parse_args()
    print(evaluate(args.output_dir, with_codex=args.with_codex))
