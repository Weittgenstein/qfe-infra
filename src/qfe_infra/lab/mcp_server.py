"""Expose only the host's authorized lab.v1 operations on local MCP stdio."""
import argparse
import asyncio
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp_types as types

from . import LabTools, VERSION, synthetic_tools
from ._names import for_entry_point


def server(tools: LabTools) -> Server:
    catalog = tools.describe()
    visible = []
    for entry in catalog["operations"]:
        operation = entry["name"]
        schema = entry["input_schema"]
        for bound in ("version", "operation"):
            del schema["properties"][bound]
            schema["required"].remove(bound)
        visible.append(types.Tool(
            name=f"lab_{operation}", description=entry["description"],
            input_schema=schema, output_schema=catalog["output_schema"],
            annotations=types.ToolAnnotations(read_only_hint=operation == "show", destructive_hint=False,
                                              idempotent_hint=True, open_world_hint=False),
        ))

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=visible)

    async def call_tool(ctx, params):
        args = params.arguments or {}
        name = params.name[4:] if params.name.startswith("lab_") else "unknown"
        # The transport binds both fields. A client cannot route a show call to run.
        version = None if "version" in args or "operation" in args else VERSION
        payload = {**args, "operation": name, "version": version}
        receipt = await asyncio.to_thread(tools.call, payload)
        return types.CallToolResult(
            content=[types.TextContent(text=receipt.model_dump_json())],
            structured_content=receipt.model_dump(mode="json"), is_error=receipt.status == "error",
        )

    return Server(for_entry_point(__spec__).lab, version=VERSION, on_list_tools=list_tools, on_call_tool=call_tool,
                  instructions="Synthetic research only. Check complete, failed and replay_matched separately.")


async def serve(tools):
    adapter = server(tools)
    async with stdio_server() as (reader, writer):
        await adapter.run(reader, writer, adapter.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--client", choices=("mcp", "codex", "claude", "agy"), default="mcp")
    parser.add_argument("--read-only", action="store_true")
    args = parser.parse_args()
    asyncio.run(serve(synthetic_tools(args.root, caller_id=args.client, read_only=args.read_only)))


if __name__ == "__main__":
    main()
