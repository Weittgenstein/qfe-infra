"""Study investment, retention, competitive lending and default in a synthetic firm."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.economics.dynamic_firm import dynamic_firm_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dynamic_firm"))
    args = parser.parse_args()
    try:
        path = save_tables(args.output_dir, *dynamic_firm_study())
    except (OSError, RuntimeError, ArithmeticError, ValueError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())


if __name__ == "__main__":
    main()
