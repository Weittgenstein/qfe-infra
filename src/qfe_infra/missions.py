"""Local client and optional single-mission MCP stdio service for the synthetic QAH task."""
import argparse
import asyncio
import json
from pathlib import Path
import sqlite3

from .experiments.registry import ExperimentBusy
from .lab._names import for_entry_point
from .qah import (Budget, LocalModel, Scripted, cancel_mission, create_mission,
                  mission_status, resume_mission)


def _model(path):
    return LocalModel(path) if path else Scripted()


def _view(summary):
    return {k: v for k, v in summary.items() if k != "evidence"}


async def serve(root, mid, *, read_only=False, model=None):
    """The host binds root, the only visible mission and the adapter, outside tool arguments."""
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    import mcp_types as types

    mission_status(root, mid)
    actions = {"qah_status": lambda: mission_status(root, mid)}
    if not read_only:
        actions.update(qah_resume=lambda: resume_mission(root, mid, model),
                       qah_cancel=lambda: cancel_mission(root, mid))
    schema = dict(type="object", properties={"mission_id": {"type": "string", "const": mid}},
                  required=["mission_id"], additionalProperties=False)

    async def list_tools(ctx, params):
        tools = [types.Tool(name=name, input_schema=schema,
                            description=f"{name[4:].capitalize()} the bound synthetic mission.",
                            annotations=types.ToolAnnotations(read_only_hint=name == "qah_status",
                                                              open_world_hint=False, idempotent_hint=True))
                 for name in actions]
        return types.ListToolsResult(tools=tools)

    async def call_tool(ctx, params):
        error = True
        if params.name not in actions or params.arguments != {"mission_id": mid}:
            data = {"error": "denied"}
        else:
            try:
                data = _view(await asyncio.to_thread(actions[params.name]))
                error = False
            except ExperimentBusy:
                data = {"error": "busy"}
            except (ValueError, OSError, sqlite3.Error):
                data = {"error": "unavailable"}
        return types.CallToolResult(content=[types.TextContent(text=json.dumps(data))],
                                    structured_content=data, is_error=error)

    server = Server(for_entry_point(__spec__).missions, version="qah.v1",
                    on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("create", "resume", "status", "cancel", "stdio"):
        command = commands.add_parser(name)
        if name != "create":
            command.add_argument("mission_id")
        if name in ("create", "resume", "stdio"):
            command.add_argument("--model", type=Path, help="Host-selected local SmolLM2 GGUF")
        if name == "create":
            command.add_argument("--seconds", type=float, default=90.)
        if name == "resume":
            command.add_argument("--max-steps", type=int)
        if name == "stdio":
            command.add_argument("--read-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.action == "create":
            mid = create_mission(args.root, _model(args.model), budget=Budget(seconds=args.seconds))
            result = mission_status(args.root, mid)
        elif args.action == "status":
            result = mission_status(args.root, args.mission_id)
        elif args.action == "cancel":
            result = cancel_mission(args.root, args.mission_id)
        elif args.action == "resume":
            result = resume_mission(args.root, args.mission_id, _model(args.model), max_steps=args.max_steps)
        else:
            model = None if args.read_only else _model(args.model)
            asyncio.run(serve(args.root, args.mission_id, read_only=args.read_only, model=model))
            return 0
    except (ValueError, OSError, sqlite3.Error, ExperimentBusy):
        print(json.dumps({"error": "mission_unavailable"}))
        return 1
    print(json.dumps(_view(result), allow_nan=False))
    return int(args.action == "resume" and result["status"] not in ("running", "completed"))


if __name__ == "__main__":
    raise SystemExit(main())
