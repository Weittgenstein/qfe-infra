"""Publish CSV tables and a strict JSON summary together."""
import json
from pathlib import Path
from uuid import uuid4


def save_tables(root, summary, tables):
    """Use internal table names and publish only after every write succeeds."""
    root = Path(root)
    token = uuid4().hex
    stage = root / (".incomplete-" + token)
    stage.mkdir(parents=True)
    for name, frame in tables.items():
        frame.to_csv(stage / f"{name}.csv")
    (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                        encoding="utf-8")
    return stage.rename(root / token)
