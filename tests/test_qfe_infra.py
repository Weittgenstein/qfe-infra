"""Check canonical modules and the historical import and archive boundary."""
from importlib import import_module
from importlib.resources import files
import json
import pickle
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("first,second", [
    ("quant_engine", "qfe_infra"),
    ("qfe_infra", "quant_engine"),
])
def test_import_identity_in_fresh_interpreter(first, second, tmp_path):
    code = """
import importlib, sys
from pathlib import Path
a, b = sys.argv[1:]
one = importlib.import_module(a)
if a == "qfe_infra":
    assert "quant_engine" not in sys.modules
else:
    # Before any explicit submodule import, old scripts could use q.config directly.
    assert one.config.BacktestConfig is one.BacktestConfig
    assert one.backtest.Backtest is one.Backtest
    assert one.event.FillEvent.__module__ == "qfe_infra.event"
    assert {"config", "backtest", "event"} <= set(dir(one))
two = importlib.import_module(b)
assert one.__all__ == two.__all__
assert all(getattr(one, n) is getattr(two, n) for n in one.__all__)
assert not set(sys.modules).intersection({'torch', 'mcp', 'sklearn', 'psycopg', 'llama_cpp'})
for suffix in ('event', 'datasets.migrate', 'economics.hank', 'paper.account', 'ml.rolling'):
    original = importlib.import_module(a + '.' + suffix)
    alias = importlib.import_module(b + '.' + suffix)
    assert original is alias
    assert alias.__spec__.name == 'qfe_infra.' + suffix
    assert alias.__package__ == alias.__name__.rpartition('.')[0]
    assert "qfe_infra" in Path(alias.__file__).parts
"""
    subprocess.run([sys.executable, "-I", "-c", code, first, second], cwd=tmp_path, check=True)


def test_historical_pickle_globals_resolve_to_canonical_classes():
    from qfe_infra import BacktestConfig
    from qfe_infra.event import FillEvent

    # Protocol 0 GLOBAL records refer to the original module and class by name.
    for record, cls in [(b"cquant_engine.config\nBacktestConfig\n.", BacktestConfig),
                        (b"cquant_engine.event\nFillEvent\n.", FillEvent)]:
        assert pickle.loads(record) is cls
        assert cls.__module__.startswith("qfe_infra.")
        assert b"qfe_infra." in pickle.dumps(cls)


def test_packaged_resources_and_exports():
    import qfe_infra
    from qfe_infra.event import FillEvent
    from quant_engine.event import FillEvent as LegacyFill

    assert FillEvent is LegacyFill
    demo = files(qfe_infra).joinpath("DEMO.csv").read_bytes()
    assert demo.rstrip(b"\n") == Path("examples/data/DEMO.csv").read_bytes().rstrip(b"\n")
    for package, resource in [("lab", "skills/qfe-lab/SKILL.md"), ("lab", "skills/quant-lab/SKILL.md"),
                              ("economics", "julia/batch.jl"),
                              ("datasets", "migrations/001_initial.sql")]:
        asset = files(f"qfe_infra.{package}").joinpath(resource)
        assert asset.is_file()
        assert asset == files(f"quant_engine.{package}").joinpath(resource)
    with pytest.raises(ModuleNotFoundError):
        import_module("qfe_infra.unknown_module")


@pytest.mark.parametrize("suffix", [
    "datasets", "experiments", "lab", "lab.profiles", "lab.mcp_server",
    "missions", "paper", "paper.manage",
])
@pytest.mark.parametrize("package", ["qfe_infra", "quant_engine"])
def test_module_cli_from_outside_checkout(tmp_path, suffix, package):
    cmd = [sys.executable, "-I", "-m", f"{package}.{suffix}", "--help"]
    assert "usage:" in subprocess.check_output(cmd, cwd=tmp_path, text=True)


def test_demo_and_legacy_cli_match(tmp_path):
    demo = [str(Path(sys.executable).with_name("qfe")), "demo"]
    csv_dir = str(Path("examples/data").resolve())
    args = ["--csv-dir", csv_dir, "--symbols", "DEMO", "--strategy", "buyhold"]
    module = [sys.executable, "-I", "-m"]
    commands = [demo, [*module, "qfe_infra", "demo"], [*module, "qfe_infra", *args],
                [*module, "quant_engine", *args]]
    results = [json.loads(subprocess.check_output(cmd, cwd=tmp_path, text=True)) for cmd in commands]
    assert all(result == results[0] for result in results)
    assert results[0]["final_equity"] == 100798.70 and results[0]["total_commission"] == 1.30
    assert not list(tmp_path.iterdir())
