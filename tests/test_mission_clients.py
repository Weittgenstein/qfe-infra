import asyncio
import json
import socket
import subprocess
import sys

from mcp import Client, StdioServerParameters
import pytest

from qfe_infra.qah import Scripted, create_mission, mission_status


def args(root, *commands, package="qfe_infra"):
    return ["-m", f"{package}.missions", "--root", str(root), *commands]


def cli(root, *commands, code=0):
    result = subprocess.run([sys.executable, *args(root, *commands)], text=True,
                            capture_output=True, timeout=30)
    assert result.returncode == code, result.stderr
    return json.loads(result.stdout)


def test_disconnect_between_cli_commands(tmp_path):
    mid = cli(tmp_path, "create")["mission_id"]
    pending = cli(tmp_path, "resume", mid, "--max-steps", "2")
    assert pending["attempts"] == 2 and pending["phase"] == "ready"
    assert cli(tmp_path, "status", mid) == pending
    finished = cli(tmp_path, "resume", mid)
    assert finished["status"] == "completed" and finished["attempts"] == 12
    assert "evidence" not in finished
    assert cli(tmp_path, "status", "../secret", code=1) == {"error": "mission_unavailable"}


def client(root, mid, *flags, package="qfe_infra"):
    commands = args(root, "stdio", mid, *flags, package=package)
    return Client(StdioServerParameters(command=sys.executable, args=commands),
                  read_timeout_seconds=20)


def test_bound_stdio_reconnect_and_cancel(tmp_path):
    try:
        left, right = socket.socketpair()
        with left, right:
            left.sendall(b"x")
    except PermissionError:
        pytest.skip("MCP stdio needs local socketpair writes for asyncio wakeups")
    mid = create_mission(tmp_path, Scripted())
    other = create_mission(tmp_path, Scripted())
    pending = cli(tmp_path, "resume", mid, "--max-steps", "2")

    async def call(session, operation, target=mid, error=False, **extra):
        response = await session.call_tool("qah_"+operation, dict(mission_id=target, **extra))
        assert response.is_error == error
        assert response.structured_content == json.loads(response.content[0].text)
        return response.structured_content

    async def exercise():
        async with client(tmp_path, mid, "--read-only") as session:
            assert (session.server_info.name, session.server_info.version) == ("qfe_missions", "qah.v1")
            assert [x.name for x in (await session.list_tools()).tools] == ["qah_status"]
            assert await call(session, "status") == pending
            assert await call(session, "resume", error=True) == {"error": "denied"}
        async with client(tmp_path, mid) as session:
            assert await call(session, "cancel", other, error=True) == {"error": "denied"}
            assert await call(session, "resume", budget=1000, error=True) == {"error": "denied"}
            report = await call(session, "resume")
            assert report["status"] == "completed" and report["attempts"] == 12
        async with client(tmp_path, mid, "--read-only", package="quant_engine") as session:
            assert (session.server_info.name, session.server_info.version) == ("quant_missions", "qah.v1")
            assert await call(session, "status") == report
        async with client(tmp_path, other) as session:
            assert (await call(session, "cancel", other))["cancel_requested"]
            assert (await call(session, "resume", other))["status"] == "cancelled"

    asyncio.run(exercise())
    assert mission_status(tmp_path, other)["calls"] == 0
