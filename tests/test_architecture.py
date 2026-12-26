import ast
from pathlib import Path

import pandas as pd
import pytest

from qfe_infra.reports import save_tables
from tools.architecture import inventory


def test_examples_use_public_imports():
    for source in Path("examples").rglob("*.py"):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("qfe_infra"):
                assert "._" not in node.module, source
                assert not any(a.name.startswith("_") and a.name != "__version__" for a in node.names), source


def test_dependency_direction():
    modules = {name: edges for name, edges, _, _ in inventory(Path("src/qfe_infra"))}
    for leaf in ("numeric", "reports"):
        assert modules["qfe_infra." + leaf] == []
    for name, edges in modules.items():
        if name.partition(".")[2].partition(".")[0] in {"economics", "econometrics", "control", "risk", "corporate"}:
            assert "qfe_infra.qah" not in edges
            assert not any(e.startswith("qfe_infra.lab.") for e in edges)


def test_shared_writer_and_legacy_identity(tmp_path):
    from quant_engine._reports import save_tables as old

    assert old is save_tables
    df = pd.DataFrame({"return": [.01]})
    for bad in ["../escape", "a/b", "a\\b", "", "C:table"]:
        with pytest.raises(ValueError):
            save_tables(tmp_path, {}, {bad: df})
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        save_tables(tmp_path, {"invalid": float("nan")}, {"bars": df})
    assert all(p.name.startswith(".incomplete-") for p in tmp_path.iterdir())
    published = save_tables(tmp_path, {"count": 1}, {"bars": df})
    pd.testing.assert_frame_equal(pd.read_csv(published/"bars.csv", index_col=0), df)
