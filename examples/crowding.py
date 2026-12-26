"""Verify the trade crowding game and save the population and individual histories."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.economics.crowding import crowding_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/crowding"))
    args = parser.parse_args()
    try:
        path = save_tables(args.output_dir, *crowding_study())
    except (OSError, RuntimeError, ArithmeticError, ValueError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())


if __name__ == "__main__":
    main()
