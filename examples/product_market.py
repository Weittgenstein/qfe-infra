"""Estimate synthetic demand and trace a cost change into quarterly issuer profit."""
import argparse
from contextlib import redirect_stdout
from pathlib import Path
import sys

from qfe_infra.reports import save_tables
from qfe_infra.economics.product_market import product_market_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/product_market"))
    parser.add_argument("--with-pyblp", action="store_true")
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            results = product_market_study(with_pyblp=args.with_pyblp)
        path = save_tables(args.output_dir, *results)
    except (OSError, ImportError, RuntimeError, ArithmeticError, ValueError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())


if __name__ == "__main__":
    main()
