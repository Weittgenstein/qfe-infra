"""Local App Server integration for the editable checkout. No prompts, credentials or network."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from examples.lab_tools import require, workspace_profile


@asynccontextmanager
async def codex(workspace):
    """Use a disposable, offline App Server with one ephemeral MCP connection scope."""
    executable = shutil.which("codex")
    require(executable and shutil.which("bwrap"), "codex and bubblewrap availability")
    identity, _, skill_path = workspace_profile(workspace)
    skill_name = skill_path.parent.name
    state = workspace.parent / "state"
    state.mkdir(exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as folder:
        config = Path(folder) / ".codex"
        config.mkdir()
        (config / "config.toml").write_text(
            '[projects."/work"]\ntrust_level = "trusted"\n[analytics]\nenabled = false\n')
        env = dict(HOME="/profile", CODEX_HOME="/profile/.codex", PATH="/usr/bin:/bin", LANG="C.UTF-8")
        cmd = ["bwrap", "--die-with-parent", "--unshare-all", "--ro-bind", "/usr", "/usr",
               "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc",
               "--tmpfs", "/tmp", "--bind", folder, "/profile", "--ro-bind", workspace, "/work",
               "--bind", state, state, "--ro-bind", Path(executable).resolve(), "/opt/codex"]
        # Match the baseline's implementation digest and Git revision inside the namespace.
        for item in (".venv", "src", ".git", ".gitignore"):
            cmd.extend(["--ro-bind", repo / item, repo / item])
        cmd.extend(["--chdir", "/work", "--", "/opt/codex"])
        version = subprocess.check_output([*cmd, "--version"], env=env, text=True, timeout=15).strip()
        proc = await asyncio.create_subprocess_exec(
            *cmd, "app-server", "-c", f'mcp_servers.{identity}.env.GIT_DISCOVERY_ACROSS_FILESYSTEM="true"',
            env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=2**20)
        seq = 0

        async def rpc(method, **params):
            nonlocal seq
            seq += 1
            message = dict(jsonrpc="2.0", method=method, params=params)
            if method != "initialized":
                message["id"] = seq
            async with asyncio.timeout(45):
                proc.stdin.write((json.dumps(message) + "\n").encode())
                await proc.stdin.drain()
                if "id" in message:
                    while line := await proc.stdout.readline():
                        reply = json.loads(line)
                        require("method" not in reply or "id" not in reply, "unexpected client request")
                        if reply.get("id") == seq:
                            require("result" in reply, method)
                            return reply["result"]
                    raise RuntimeError(f"App Server disconnected during {method}")

        try:
            await rpc("initialize", clientInfo=dict(name="qfe_lab_test", version="1"),
                      capabilities=dict(experimentalApi=True))
            await rpc("initialized")
            skills = await rpc("skills/list", cwds=["/work"], forceReload=True)
            require(any(skill["name"] == skill_name and skill["enabled"]
                        for row in skills["data"] for skill in row["skills"]), "Codex skill")
            # App Server requires a scope ID to call MCP tools. Never start a model turn.
            scope = await rpc("thread/start", ephemeral=True, cwd="/work", approvalPolicy="never",
                              sandbox="read-only")
            thread = scope["thread"]["id"]
            catalog = await rpc("mcpServerStatus/list", threadId=thread)
            servers = [s for s in catalog["data"] if s["name"] == identity]
            require(len(servers) == 1, "Codex MCP server")

            async def call(name, args):
                result = await rpc("mcpServer/tool/call", threadId=thread, server=identity,
                                   tool=name, arguments=args)
                return result["isError"], result["structuredContent"], result["content"][0]["text"]

            yield call, dict(version=version, tools=sorted(servers[0]["tools"]), server=identity, skill=skill_name)
        finally:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3)
            except TimeoutError:
                proc.kill()
                await proc.wait()
