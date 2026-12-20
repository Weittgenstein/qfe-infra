"""Create a fresh synthetic workspace for an external client without changing user settings."""
import argparse
from importlib.resources import files
import json
from pathlib import Path
import shlex
import sys

from ._names import CURRENT, LEGACY, for_entry_point


CONFIGS = {
    "codex": ".codex/config.toml",
    "claude": ".mcp.json",
    "agy": ".agents/mcp_config.json",
}


def prepare(root, client, *, read_only=False, legacy=False) -> Path:
    """Use absolute commands so that stdio and the CLI address the same task from any cwd."""
    if client not in CONFIGS:
        raise ValueError("Unknown lab client")
    names = LEGACY if legacy else CURRENT
    base = Path(root).resolve() / client
    base.mkdir(parents=True, mode=0o700, exist_ok=False)
    workspace = base / "workspace"
    state = base / "state"
    config = workspace / CONFIGS[client]
    config.parent.mkdir(parents=True, exist_ok=True)
    # Resolve a checkout alias without following the venv interpreter to system Python.
    executable = Path(sys.executable)
    python = str(executable.parent.resolve() / executable.name)
    options = ["--root", str(state)] + (["--read-only"] if read_only else [])
    args = ["-I", "-m", f"{names.package}.lab.mcp_server", *options, "--client", client]
    if client == "codex":
        text = (f"[mcp_servers.{names.lab}]\n"
                f"command = {json.dumps(python, ensure_ascii=False)}\n"
                f"args = {json.dumps(args, ensure_ascii=False)}\n")
    else:
        server = dict(command=python, args=args)
        if client == "claude":
            server["type"] = "stdio"
        text = json.dumps({"mcpServers": {names.lab: server}}, indent=2) + "\n"
    config.write_text(text, encoding="utf-8")

    skills = workspace / (".claude" if client == "claude" else ".agents") / "skills" / names.skill
    skills.mkdir(parents=True)
    skill = files("qfe_infra.lab").joinpath("skills", names.skill, "SKILL.md")
    (skills / "SKILL.md").write_bytes(skill.read_bytes())

    command = shlex.join([python, "-I", "-m", f"{names.package}.lab", *options])
    launcher = workspace / "lab"
    launcher.write_text(f'''#!/bin/sh
if [ "$#" -eq 0 ]; then exec {command}; fi
if [ "$#" -eq 1 ] && [ "$1" = "--describe" ]; then exec {command} --describe; fi
exit 2
''', encoding="utf-8")
    launcher.chmod(0o700)
    return workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", choices=CONFIGS)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--read-only", action="store_true")
    parser.add_argument("--legacy", action="store_true", default=for_entry_point(__spec__) is LEGACY,
                        help="Use the 0.2.0 workspace names quant-lab and quant_lab")
    args = parser.parse_args()
    try:
        print(prepare(args.root, args.client, read_only=args.read_only, legacy=args.legacy))
    except FileExistsError:
        parser.error("Use a fresh client directory to preserve prior settings and evidence")


if __name__ == "__main__":
    main()
