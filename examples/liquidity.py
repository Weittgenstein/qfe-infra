"""Check CE11 quotes, adverse-selection transfers and a single Gaussian auction."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.economics.liquidity import liquidity_study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/liquidity"))
    args = parser.parse_args()
    print((save_tables(args.output_dir, *liquidity_study()) / "summary.json").resolve())
