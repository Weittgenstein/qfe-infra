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
from .. import capabilities, model_catalog
from ..experiments.archive import digest
from ._names import for_entry_point

VERSION = "integrated.v1"


def server(tools, *, max_calls=32, seconds=90.):
    """Bind a frozen research packet or, with None, expose only public methods."""
    if (type(max_calls) is not int or not 0 < max_calls <= 512
            or type(seconds) not in (int, float) or not 0 < seconds < float("inf")):
        raise ValueError("Invalid session budget")
    schema = dict(type="object", properties={}, additionalProperties=False)
    if tools is None:
        operations = {"discover": "Search public methods by keyword. Inspect a method or read a synthetic example by id."}
        version = "capabilities.v1"
        schema["properties"] = {
            "view": dict(type="string", enum=["overview", "search", "inspect", "evidence"]),
            "term": dict(type="string", maxLength=200, description="Keywords or method id. Omit for overview."),
        }
        instructions = ("Use overview for scope and search for candidates. Inspect assumptions before using examples. "
                        "An empty result can mean missing coverage. Discovery grants no study or account access.")
    elif isinstance(tools, model_catalog.ModelTools):
        operations, version = model_catalog.OPERATIONS, "models.v1"
        instructions = ("Check the period, jurisdiction, level and evidence before selecting a model. "
                        "Respect abstentions and cite the receipt digest and cutoff.")
    else:
        operations, version = OPERATIONS, VERSION
        instructions = ("Use the frozen source and model cards. Cite the receipt digest and cutoff. "
                        "Treat a valuation gap and a quarterly forecast as separate results.")
    visible = [
        types.Tool(name=f"research_{op}", description=description,
                   input_schema=schema,
                   annotations=types.ToolAnnotations(read_only_hint=True, destructive_hint=False,
                                                     idempotent_hint=True, open_world_hint=False))
        for op, description in operations.items()
    ]
    used = 0
    started = monotonic()

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=visible)

    async def call_tool(ctx, params):
        nonlocal used
        used += 1
        receipt = dict(call=used, version=version)
        if tools is not None:
            receipt["evidence_sha256"] = tools.identity
        args = params.arguments or {}
        operation = params.name.removeprefix("research_")
        if used > max_calls or monotonic() - started >= seconds:
            receipt["error"] = "budget_exhausted"
        elif (not params.name.startswith("research_") or operation not in operations
              or args.keys() - schema["properties"].keys()):
            receipt["error"] = "denied"
        else:
            try:
                if tools is None:
                    result = capabilities.discover(**args)
                    receipt.update(operation=operation, result=result, evidence_sha256=digest(result))
                else:
                    receipt.update(tools.call(operation))
            except PermissionError:
                receipt["error"] = "denied"
            except (ValueError, TypeError, ArithmeticError):
                receipt["error"] = "invalid_evidence"
        raw = json.dumps(receipt, allow_nan=False, sort_keys=True)
        return types.CallToolResult(content=[types.TextContent(text=raw)], structured_content=json.loads(raw),
                                    is_error="error" in receipt)

    return Server(for_entry_point(__spec__).research, version=version, on_list_tools=list_tools,
                  on_call_tool=call_tool, instructions=instructions)


async def _serve(adapter):
    async with stdio_server() as (reader, writer):
        await adapter.run(reader, writer, adapter.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--brief", type=Path, help="Host-selected JSON packet. Defaults to synthetic SAMPLE.")
    parser.add_argument("--snapshot", type=Path, help="Optional trusted local reference model")
    parser.add_argument("--capabilities", action="store_true", help="Public method discovery only")
    parser.add_argument("--max-calls", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=90.)
    model_catalog._arguments(parser, required=False)
    args = parser.parse_args()
    if args.capabilities:
        if any(x is not None for x in (args.brief, args.snapshot, args.models_as_of, args.question,
                                       args.period, args.level, args.country, args.edition, args.pin)):
            parser.error("Use a separate session for public capabilities")
        asyncio.run(_serve(server(None, max_calls=args.max_calls, seconds=args.seconds)))
        return
    if args.models_as_of is not None:
        if args.brief or args.snapshot:
            parser.error("Use a separate session for the issuer packet")
        tools = model_catalog._tools(args)
        asyncio.run(_serve(server(tools, max_calls=args.max_calls, seconds=args.seconds)))
        return
    if any(x is not None for x in (args.question, args.period, args.level, args.country, args.edition, args.pin)):
        parser.error("Model discovery requires --models-as-of")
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
