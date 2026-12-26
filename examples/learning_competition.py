"""Evaluate learned and fixed traders in paired book and population experiments."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.learning.competition import competition_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/learning-competition"))
    args = parser.parse_args()
    try:
        summary, tables = competition_study()
        destination = save_tables(args.output_dir, summary, tables)
    except (ValueError, OSError, ArithmeticError) as exc:
        parser.error(str(exc))
    print((destination/"summary.json").resolve())
    if summary["failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
