"""LLM26, no model or client login. Compare structured results across transports."""
import asyncio
from importlib.resources import files
import json
import socket
import subprocess
import sys

import pytest

from qfe_infra.capabilities import discover
from qfe_infra.experiments.archive import digest


def test_skill_cli_and_profile_separation(tmp_path):
    skill = files("qfe_infra.lab").joinpath("skills/qfe-lab/SKILL.md").read_text()
    assert "research_discover" in skill and "python -m qfe_infra.capabilities search" in skill
    command = [sys.executable, "-I", "-m", "qfe_infra.capabilities"]
    for args in ([], ["search", "iv"], ["inspect", "panel_iv"], ["evidence", "panel_iv"]):
        raw = subprocess.check_output([*command, *args], cwd=tmp_path)
        assert json.loads(raw) == discover(*args)
    denied = subprocess.run([sys.executable, "-I", "-m", "qfe_infra.lab.integrated",
                             "--capabilities", "--brief", "private"], capture_output=True, cwd=tmp_path)
    assert denied.returncode == 2 and b"separate session" in denied.stderr
    assert not list(tmp_path.iterdir())


def test_help_and_installed_entry_lead_to_the_same_index(tmp_path):
    from pathlib import Path

    import qfe_infra

    assert "qfe capabilities" in qfe_infra.__doc__
    cli = str(Path(sys.executable).with_name("qfe"))
    assert b"qfe capabilities" in subprocess.check_output([cli, "--help"], cwd=tmp_path)
    for args in ([], ["search", "stock revaluation"], ["inspect", "settlement"]):
        raw = subprocess.check_output([cli, "capabilities", *args], cwd=tmp_path)
        assert json.loads(raw) == discover(*args)
    assert not list(tmp_path.iterdir())


def test_qah_receives_bounded_public_descriptions_without_new_actions():
    from qfe_infra import model_mission as mission

    study = mission.benchmark()
    prompt, letters = mission._question(study, None, [])
    assert len(prompt.encode()) <= mission.LIMITS.context_bytes
    assert set(letters.values()) == {"ar1", "capital_saving"}
    assert json.loads(prompt.splitlines()[2])["methods"] == {
        key: discover("inspect", key)["title"] for key in letters.values()}
    assert mission.Analyst().choose(prompt, letters, 100).action == "ar1"


def test_discovery_session_cannot_read_studies_or_issue_orders():
    try:
        left, right = socket.socketpair()
        with left, right:
            left.sendall(b".")
    except PermissionError:
        pytest.skip("MCP stdio needs local socketpair writes for asyncio wakeups")

    async def run():
        from mcp import Client, StdioServerParameters

        server = StdioServerParameters(command=sys.executable, args=[
            "-I", "-m", "qfe_infra.lab.integrated", "--capabilities", "--max-calls", "8"])
        async with Client(server, read_timeout_seconds=15) as client:
            assert (client.server_info.name, client.server_info.version) == ("qfe_research", "capabilities.v1")
            tool, = (await client.list_tools()).tools
            assert tool.name == "research_discover" and tool.annotations.read_only_hint
            for i, args in enumerate([{}, dict(view="search", term="hank"),
                                      dict(view="inspect", term="distributional_hank"),
                                      dict(view="evidence", term="distributional_hank")], 1):
                result = discover(**args)
                receipt = await client.call_tool(tool.name, args)
                assert receipt.structured_content == dict(call=i, operation="discover", version="capabilities.v1",
                                                          result=result, evidence_sha256=digest(result))
            for name, args in [("research_model_evidence", {}), ("research_paper_order", {}),
                               (tool.name, {"file": "private"}), (tool.name, {"term": "private"*50})]:
                receipt = await client.call_tool(name, args)
                assert receipt.is_error and "private" not in receipt.content[0].text
            limit = await client.call_tool(tool.name, {})
            assert limit.structured_content["error"] == "budget_exhausted"

    asyncio.run(run())
