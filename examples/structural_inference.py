"""Recover informed order flow and audit repeated coverage on synthetic signs, offline."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.economics.structural_inference import structural_inference_study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/structural_inference"))
    args = parser.parse_args()
    summary, tables = structural_inference_study()
    print((save_tables(args.output_dir, summary, tables) / "summary.json").resolve())
