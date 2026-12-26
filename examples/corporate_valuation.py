"""Reconcile a synthetic nominal USD issuer's firm, equity and dividend values."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.corporate.valuation import valuation_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/corporate_valuation"))
    parser.add_argument("--check-npv", action="store_true", help="Also check the NPV with numpy-financial")
    args = parser.parse_args()
    try:
        path = save_tables(args.output_dir, *valuation_study(check_npv=args.check_npv))
    except (OSError, ImportError, ArithmeticError, ValueError) as exc:
        parser.error(str(exc))
    print((path / "summary.json").resolve())


if __name__ == "__main__":
    main()
