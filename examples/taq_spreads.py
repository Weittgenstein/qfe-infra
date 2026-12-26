"""Decompose observed full spreads in a local, audited Daily TAQ sample."""
import argparse
from importlib.metadata import version
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.microstructure.spreads import from_archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="Directory written by examples/taq_sample.py")
    parser.add_argument("--output", type=Path, default=Path("outputs/taq_spreads"))
    args = parser.parse_args(argv)
    report, by_symbol, audit = from_archive(args.sample)
    report["libraries"] = {name: version(name) for name in ("numpy", "pandas", "pyarrow")}
    output = save_tables(args.output, report, dict(by_symbol=by_symbol, audit=audit.set_index("trade_row")))
    print(output / "summary.json")


if __name__ == "__main__":
    main()
