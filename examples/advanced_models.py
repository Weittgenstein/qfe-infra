"""Compare matched synthetic OOS forecasts and separately estimate neural pricing errors."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/advanced_models"))
    args = parser.parse_args()
    try:
        from qfe_infra.ml.advanced import advanced_study
    except ImportError as exc:
        parser.error(f"Install the advanced extra. {exc}")
    try:
        summary, tables = advanced_study()
        print((save_tables(args.output_dir, summary, tables)/"summary.json").resolve())
    except (ValueError, RuntimeError, ArithmeticError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
