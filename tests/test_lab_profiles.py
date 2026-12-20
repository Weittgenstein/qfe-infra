from importlib.resources import files
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from qfe_infra.lab import synthetic_tools
from qfe_infra.lab.profiles import prepare


def test_legacy_and_current_skills_describe_the_same_benchmark():
    skills = files("qfe_infra.lab").joinpath("skills")
    current = skills.joinpath("qfe-lab", "SKILL.md").read_text(encoding="utf-8")
    legacy = skills.joinpath("quant-lab", "SKILL.md").read_text(encoding="utf-8")
    assert current == legacy.replace("quant-lab", "qfe-lab").replace("quant_lab", "qfe_lab")


@pytest.mark.parametrize("module,skill", [("qfe_infra", "qfe-lab"), ("quant_engine", "quant-lab")])
def test_profile_cli_preserves_the_invoked_namespace(tmp_path, module, skill):
    command = [sys.executable, "-I", "-m", f"{module}.lab.profiles", "agy",
               "--read-only", "--root", str(tmp_path)]
    subprocess.run(command, cwd=tmp_path, check=True)
    workspace = tmp_path / "agy" / "workspace"
    assert (workspace / ".agents" / "skills" / skill / "SKILL.md").is_file()
    assert f"-m {module}.lab " in (workspace / "lab").read_text()


def test_launchers_survive_retiring_a_checkout_symlink(tmp_path, monkeypatch):
    checkout = tmp_path / "qfe-infra"
    binary = checkout / ".venv" / "bin" / "python"
    binary.parent.mkdir(parents=True)
    binary.symlink_to(sys.executable)
    alias = tmp_path / "old-checkout"
    alias.symlink_to(checkout, target_is_directory=True)
    monkeypatch.setattr(sys, "executable", str(alias / binary.relative_to(checkout)))
    workspace = prepare(alias / "profiles", "agy", read_only=True)
    alias.unlink()
    server = json.loads((workspace / ".agents/mcp_config.json").read_text())["mcpServers"]["qfe_lab"]
    assert server["command"] == str(binary)
    launcher = (workspace / "lab").read_text()
    assert str(binary) in launcher and str(alias) not in launcher


@pytest.mark.parametrize("legacy,package,skill_name,identity", [
    (False, "qfe_infra", "qfe-lab", "qfe_lab"),
    (True, "quant_engine", "quant-lab", "quant_lab"),
])
@pytest.mark.parametrize("client,config,skills", [
    ("codex", ".codex/config.toml", ".agents"),
    ("claude", ".mcp.json", ".claude"),
    ("agy", ".agents/mcp_config.json", ".agents"),
])
def test_fresh_client_workspace_binds_both_transports(tmp_path, client, config, skills, legacy,
                                                      package, skill_name, identity):
    root = tmp_path / """a ' " $HOME"""
    workspace = prepare(root, client, read_only=True, legacy=legacy)
    state = workspace.parent / "state"
    text = (workspace / config).read_text()
    servers = tomllib.loads(text)["mcp_servers"] if client == "codex" else json.loads(text)["mcpServers"]
    assert list(servers) == [identity]
    server = servers[identity]
    if client == "claude":
        assert server.pop("type") == "stdio"
    executable = Path(sys.executable)
    assert server == {"command": str(executable.parent.resolve() / executable.name), "args": [
        "-I", "-m", f"{package}.lab.mcp_server", "--root", str(state), "--read-only", "--client", client,
    ]}
    path = workspace / skills / "skills" / skill_name / "SKILL.md"
    assert list(workspace.rglob("SKILL.md")) == [path]
    skill = path.read_text()
    assert skill.startswith(f"---\nname: {skill_name}\ndescription: ")
    assert f"Use the {identity} MCP server." in skill
    description = skill.splitlines()[2]
    assert "QFE Infra" in description and "lab.v1" in description
    plan = json.loads(skill.split("```json\n")[1].split("\n```")[0])
    assert plan["factors"] == ["REV_5", "MOM_20", "MOM_252_21"] and plan["horizons"] == [1, 5]

    launcher = workspace / "lab"
    assert f"-m {package}.lab " in launcher.read_text()
    catalog = json.loads(subprocess.check_output([launcher, "--describe"], cwd=tmp_path))
    assert [o["name"] for o in catalog["operations"]] == ["show"]
    denied = subprocess.run([launcher], cwd=tmp_path, capture_output=True,
                            input=json.dumps(dict(plan, operation="declare", version="lab.v1")), text=True)
    assert denied.returncode == 1 and json.loads(denied.stdout)["error"] == "denied"
    assert subprocess.run([launcher, "--root", str(tmp_path)], cwd=tmp_path).returncode == 2
    assert len(synthetic_tools(state, caller_id="grader", read_only=True).events()) == 1
    assert not list(tmp_path.rglob("registry.sqlite3"))

    with pytest.raises(FileExistsError):
        prepare(root, client, legacy=not legacy)
    assert (workspace / config).read_text() == text
