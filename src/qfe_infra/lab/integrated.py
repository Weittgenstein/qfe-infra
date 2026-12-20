"""A separate, host-bound research MCP endpoint with no holdout or trading capability."""
import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic

from mcp.server import Server
from mcp.server.stdio import stdio_server
import mcp_types as types

from ..integrated_research import Brief, OPERATIONS, ResearchTools, benchmark
from ._names import for_entry_point

VERSION = "integrated.v1"


def server(tools, *, max_calls=32, seconds=90.):
    """Scope all operations to the already admitted packet for one local session."""
    if (type(max_calls) is not int or not 0 < max_calls <= 512
            or type(seconds) not in (int, float) or not 0 < seconds < float("inf")):
        raise ValueError("Invalid session budget")
    visible = [
        types.Tool(name=f"research_{op}", description=description,
                   input_schema=dict(type="object", properties={}, additionalProperties=False),
                   annotations=types.ToolAnnotations(read_only_hint=True, destructive_hint=False,
                                                     idempotent_hint=True, open_world_hint=False))
        for op, description in OPERATIONS.items()
    ]
    used = 0
    started = monotonic()

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=visible)

    async def call_tool(ctx, params):
        nonlocal used
        used += 1
        receipt = dict(call=used, version=VERSION, evidence_sha256=tools.identity)
        if used > max_calls or monotonic() - started >= seconds:
            receipt["error"] = "budget_exhausted"
        elif params.arguments or not params.name.startswith("research_"):
            receipt["error"] = "denied"
        else:
            try:
                receipt.update(tools.call(params.name.removeprefix("research_")))
            except PermissionError:
                receipt["error"] = "denied"
            except (ValueError, TypeError, ArithmeticError):
                receipt["error"] = "invalid_evidence"
        raw = json.dumps(receipt, allow_nan=False, sort_keys=True)
        return types.CallToolResult(content=[types.TextContent(text=raw)], structured_content=json.loads(raw),
                                    is_error="error" in receipt)

    return Server(for_entry_point(__spec__).research, version=VERSION, on_list_tools=list_tools, on_call_tool=call_tool,
                  instructions="Use the frozen source and model cards. Cite the receipt digest and cutoff. "
                               "Treat a valuation gap and a quarterly forecast as separate results.")


async def _serve(adapter):
    async with stdio_server() as (reader, writer):
        await adapter.run(reader, writer, adapter.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", type=Path, help="Host-selected JSON packet. Defaults to synthetic SAMPLE.")
    parser.add_argument("--snapshot", type=Path, help="Optional trusted local reference model")
    parser.add_argument("--max-calls", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=90.)
    args = parser.parse_args()
    brief = benchmark()
    if args.brief:
        values = json.loads(args.brief.read_text(encoding="utf-8"))
        values["history"] = tuple(values.get("history", []))
        values["demand_history"] = tuple(map(tuple, values.get("demand_history", [])))
        brief = Brief(**values)
    tools = ResearchTools(brief, snapshot=args.snapshot)
    asyncio.run(_serve(server(tools, max_calls=args.max_calls, seconds=args.seconds)))


if __name__ == "__main__":
    main()
