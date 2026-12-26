"""Publish CSV tables and a strict JSON summary together."""
import json
from pathlib import Path
from uuid import uuid4


def save_tables(root, summary, tables):
    """Stage CSV tables with simple names and expose a run only after all writes succeed."""
    for name in tables:
        if (not isinstance(name, str) or not name.strip() or name in (".", "..")
                or any(char in name for char in ("/", "\\", "\0", ":"))):
            raise ValueError("Table names must be simple file stems")
    root = Path(root)
    token = uuid4().hex
    stage = root / (".incomplete-" + token)
    stage.mkdir(parents=True)
    for name, frame in tables.items():
        frame.to_csv(stage / f"{name}.csv")
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                        encoding="utf-8")
    return stage.rename(root / token)
