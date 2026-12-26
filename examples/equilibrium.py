"""Verify CE7 equilibria and compare structural and empirical Euler errors."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.economics.pricing_study import equilibrium_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="2022–24 AAPL, MSFT and AMZN snapshot")
    parser.add_argument("--fred", type=Path, help="GDP growth vintage archive")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/equilibrium"))
    args = parser.parse_args()
    try:
        result = equilibrium_study(snapshot=args.snapshot, fred=args.fred)
        path = save_tables(args.output_dir, *result)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())


if __name__ == "__main__":
    main()
