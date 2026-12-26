"""Reconcile project investment, debt, taxes, dividends and repurchases."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.corporate.policy import policy_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/corporate_policy"))
    args = parser.parse_args()
    try:
        path = save_tables(args.output_dir, *policy_study())
    except (OSError, ArithmeticError, ValueError) as exc:
        parser.error(str(exc))
    print((path / "summary.json").resolve())


if __name__ == "__main__":
    main()
