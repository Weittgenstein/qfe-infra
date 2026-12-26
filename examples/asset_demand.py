"""Estimate CE10 asset demand and verify flow and financing price responses offline."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.economics.asset_demand import asset_demand_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/asset-demand"))
    args = parser.parse_args()
    try:
        path = save_tables(args.output_dir, *asset_demand_study())
    except (OSError, RuntimeError, ArithmeticError, ValueError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())


if __name__ == "__main__":
    main()
