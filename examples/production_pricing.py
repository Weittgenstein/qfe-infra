"""Price a held-out claim after solving a production and consumption economy."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.economics.production_pricing import production_pricing_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/production_pricing"))
    parser.add_argument("--strike", type=float, default=.65)
    args = parser.parse_args()
    try:
        path = save_tables(args.output_dir, *production_pricing_study(strike=args.strike))
    except (OSError, RuntimeError, ArithmeticError, ValueError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())


if __name__ == "__main__":
    main()
