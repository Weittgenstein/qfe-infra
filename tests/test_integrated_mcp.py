"""External clients and the local analyst receive identical read-only evidence."""
import asyncio
from dataclasses import asdict
import json
import socket
import sys

from mcp import Client, StdioServerParameters
import pytest

from qfe_infra.integrated_research import benchmark, run_tools


@pytest.mark.parametrize("mode,package,identity", [
    ("auto", "qfe_infra", "qfe_research"),
    ("legacy", "qfe_infra", "qfe_research"),
    ("auto", "quant_engine", "integrated_research"),
])
def test_read_only_mcp_has_no_route_to_scoring_or_orders(tmp_path, mode, package, identity):
    try:
        left, right = socket.socketpair()
        with left, right:
            left.sendall(b".")
    except PermissionError:
        pytest.skip("MCP stdio needs local socketpair writes for asyncio wakeups")

    async def scenario():
        expected = run_tools(benchmark())
        inputs = tmp_path / "packet.json"
        inputs.write_text(json.dumps(asdict(benchmark())))
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", f"{package}.lab.integrated", "--brief", str(inputs), "--max-calls", str(len(expected) + 3)])
        async with Client(server, mode=mode, read_timeout_seconds=15) as client:
            assert (client.server_info.name, client.server_info.version) == (identity, "integrated.v1")
            tools = (await client.list_tools()).tools
            assert [t.name for t in tools] == ["research_" + name for name in expected]
            for i, tool in enumerate(tools, 1):
                assert tool.annotations.read_only_hint
                result = await client.call_tool(tool.name, {})
                assert not result.is_error
                receipt = json.loads(result.content[0].text)
                operation = tool.name.removeprefix("research_")
                assert receipt == dict(json.loads(json.dumps(expected[operation])), call=i, version="integrated.v1")
            for name, args in [("research_open_holdout", {}), ("research_paper_order", {}),
                               ("research_sources", {"as_of": "private"})]:
                result = await client.call_tool(name, args)
                assert result.is_error and result.structured_content["error"] == "denied"
                assert "private" not in result.content[0].text
            error = await client.call_tool("research_models", {})
            assert error.is_error and error.structured_content["error"] == "budget_exhausted"

    asyncio.run(scenario())
