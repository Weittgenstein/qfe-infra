"""LLM23. Compare host-bound model discovery through Python, CLI and MCP."""
import asyncio
import json
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

from qfe_infra.model_catalog import OPERATIONS, ModelTools, Request

AS_OF = "2026-12-21T05:26:00Z"


def test_separate_conditions_and_calibrations():
    tools = ModelTools(Request(AS_OF, "transmission", "quarter"))
    assert tools.call("model_selection")["result"]["selected"] == "distributional_hank"
    assert tools.call("model_evidence")["result"] is None
    prior = tools.call("model_catalog")
    prior["result"].clear()
    assert len(tools.call("model_catalog")["result"]) >= 10
    wrong = ModelTools(Request(AS_OF, "transmission", "quarter", 1))
    assert wrong.call("model_selection")["result"]["abstention"] == "period_mismatch"
    benchmark = ModelTools(Request(AS_OF, "transmission", "model period", 1))
    card = benchmark.call("model_evidence")["result"]
    assert card["parameters"]["phi_pi"] > 1 and not card["historical_availability"]
    missing = ModelTools(Request(AS_OF, "transmission", "quarter", 2, "US"))
    assert missing.call("model_selection")["result"]["abstention"] == "no_pinned_edition"
    assert len({t.identity for t in [tools, wrong, benchmark, missing]}) == 4
    with pytest.raises(PermissionError):
        tools.call("holdout")


def test_edition_metadata_suppressed_for_mismatched_requests(monkeypatch):
    # Isolate the selector from the file-format checks exercised by the edition tests.
    pin = "d"*64
    edition = SimpleNamespace(cutoff="2026-12-19T09:00:00Z", available_at=AS_OF, name="us_hank",
                              level=2, country="US", method="calibration", parameters={"beta": .96},
                              validation={"median": .04}, diagnostics={"error": 1e-8},
                              limitations="Local response only", version="v1", sample="2022",
                              unit="goods", digest=pin, sources={"restricted": "local"})
    def load(path, *, as_of, digest):
        assert path == "host.json" and as_of == "2026-12-21T05:26:00+00:00" and digest == pin
        return edition
    monkeypatch.setitem(sys.modules, "qfe_infra.economics.editions", SimpleNamespace(load=load))

    def tools(question="transmission", level=2, country="US"):
        return ModelTools(Request(AS_OF, question, "quarter", level, country),
                          edition="host.json", pin=pin)

    result = tools().call("model_evidence")["result"]
    assert "restricted" not in json.dumps(result)
    assert result["parameters"] == {"beta": .96}
    for case in (tools(country="GB"), tools(level=3), tools(question="growth")):
        assert case.call("model_evidence")["result"] is None
        assert case.call("model_selection")["result"]["selected"] is None
    edition.available_at = "2026-12-21T05:26:01Z"
    with pytest.raises(ValueError):
        tools()


@pytest.mark.parametrize("level,country", [(True, None), (0, "US"), (2, None), (2, "USA")])
def test_invalid_request(level, country):
    with pytest.raises(ValueError):
        Request(AS_OF, "survey", "survey", level, country)


def test_cli_and_read_only_research_sessions():
    args = ["--models-as-of", AS_OF, "--question", "pricing", "--period", "month"]
    result = subprocess.check_output([sys.executable, "-m", "qfe_infra.model_catalog", *args], text=True)
    tools = ModelTools(Request(AS_OF, "pricing", "month"))
    assert json.loads(result) == [tools.call(op) for op in OPERATIONS]
    try:
        left, right = socket.socketpair()
        with left, right:
            left.sendall(b".")
    except PermissionError:
        pytest.skip("MCP stdio needs local socketpair writes for asyncio wakeups")

    async def check():
        from mcp import Client, StdioServerParameters
        server = StdioServerParameters(command=sys.executable, args=[
            "-m", "qfe_infra.lab.integrated", *args, "--max-calls", "6"])
        async with Client(server, read_timeout_seconds=15) as client:
            assert (client.server_info.name, client.server_info.version) == ("qfe_research", "models.v1")
            assert [t.name for t in (await client.list_tools()).tools] == ["research_"+k for k in OPERATIONS]
            for i, op in enumerate(OPERATIONS, 1):
                reply = await client.call_tool("research_"+op, {})
                assert reply.structured_content == dict(tools.call(op), version="models.v1", call=i)
            for name, data in [("research_model_evidence", {"edition": "private"}), ("paper", {})]:
                reply = await client.call_tool(name, data)
                assert reply.is_error and reply.structured_content["error"] == "denied"
                assert "private" not in reply.content[0].text
            assert (await client.call_tool("research_model_selection", {})).structured_content[
                "error"] == "budget_exhausted"
    asyncio.run(check())


def test_private_project_requires_host_pin_and_declared_family(tmp_path):
    from qfe_infra.economics.editions import project

    study = project(name="alternative", version="2", country="CA", method="moments",
                    unit="goods", sample="2015 to 2017", cutoff="2020-01-01T00:00:00Z",
                    available_at=AS_OF, sources={"source": "private"}, validation={"error": .02},
                    diagnostics={"converged": True}, limitations="Synthetic check", results={},
                    parameters={"model_family": "capital_saving", "period": "year", "gamma": 2})
    path = tmp_path/"project.json"
    pin = study.save(path)
    request = Request(AS_OF, "saving", "year", 3, "CA")
    selected = ModelTools(request, edition=path, pin=pin)
    assert selected.call("model_evidence")["result"]["name"] == "alternative"
    for invalid in (None, "a"*64):
        with pytest.raises(ValueError):
            ModelTools(request, edition=path, pin=invalid)
    with pytest.raises(ValueError):
        ModelTools(Request("2026-01-01T00:00:00Z", "saving", "year", 3, "CA"), edition=path, pin=pin)
