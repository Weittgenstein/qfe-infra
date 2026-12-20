"""Exercise a checked wheel in a fresh environment outside the source checkout."""
import argparse
from hashlib import sha256
from importlib.metadata import distribution
from importlib.resources import as_file, files
import json
from pathlib import Path
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory


def verify_install(folder, installed):
    """Require the exact local wheel tested by the builder, even for same-version builds."""
    report = json.loads((folder / "build.json").read_bytes())
    label = installed.version
    if report["version"] != label or installed.metadata["License-Expression"] != "Apache-2.0":
        raise ValueError("Installed distribution metadata differs from the checked release")
    name = f"qfe_infra-{label}-py3-none-any.whl"
    digest = sha256((folder / name).read_bytes()).hexdigest()
    origin = json.loads(installed.read_text("direct_url.json") or "{}")
    archive = origin.get("archive_info", {})
    # Older pip versions wrote just the single PEP 610 hash.
    if "hashes" in archive:
        matches = archive["hashes"].get("sha256") == digest
    else:
        matches = archive.get("hash") == "sha256=" + digest
    if report["sha256"].get(name) != digest or not matches:
        raise ValueError("Install the checked wheel by local file path in a fresh environment")
    return label


def smoke(folder):
    label = verify_install(folder, distribution("qfe-infra"))
    import qfe_infra
    import quant_engine
    from qfe_infra import event
    from quant_engine import event as legacy_event

    if (qfe_infra.__version__ != label or quant_engine.__version__ != label
            or qfe_infra.Backtest is not quant_engine.Backtest
            or not qfe_infra.Backtest.__module__.startswith("qfe_infra.")
            or event is not legacy_event or event.FillEvent.__module__ != "qfe_infra.event"
            or not all(Path(m.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
                       for m in (qfe_infra, quant_engine, event))):
        raise ValueError("Expected both import names to use the installed implementation")
    with as_file(files("qfe_infra").joinpath("DEMO.csv")) as bars, TemporaryDirectory() as work:
        # Simulate an old archive loading the legacy class before any public import.
        legacy_first = """
import pickle
saved = pickle.loads(b"cquant_engine.event\\nFillEvent\\n.")
from qfe_infra.event import FillEvent
if saved is not FillEvent or FillEvent.__module__ != 'qfe_infra.event':
    raise SystemExit("Legacy class did not resolve to the installed implementation")
"""
        subprocess.run([sys.executable, "-I", "-c", legacy_first], cwd=work, check=True)
        result = qfe_infra.Backtest(qfe_infra.BacktestConfig(bars.parent, ("DEMO",))).simulate_trading()
        if (result.metadata["engine_version"] != label or len(result.fills) != 1
                or result.fills.iloc[0].quantity != 100 or result.fills.iloc[0].fill_price != 103
                or result.metrics["total_commission"] != 1.30 or result.metrics["final_equity"] != 100798.70):
            raise ValueError("Installed API failed the independent DEMO ledger check")
        commands = [
            [str(Path(sysconfig.get_path("scripts")) / "qfe"), "demo"],
            [sys.executable, "-I", "-m", "qfe_infra", "demo"],
            [sys.executable, "-I", "-m", "quant_engine", "--csv-dir", str(bars.parent), "--symbols", "DEMO"],
        ]
        for command in commands:
            metrics = json.loads(subprocess.check_output(command, cwd=work))
            if metrics != result.metrics:
                raise ValueError(f"CLI metrics differ from the installed API for {command[0]}")
    print(f"qfe-infra {label} verified with Python {sys.version.split()[0]}, one fill, USD 100798.70")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory produced by tools/check_release.py")
    smoke(parser.parse_args().directory)
