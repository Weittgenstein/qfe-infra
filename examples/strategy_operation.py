"""Phase 27. Pair fixed and risk-budgeted strategy accounts on identical shocks."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.accounts.strategy_operation import operation_study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Complete 2018 AMD and AMZN raw USD snapshot")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/strategy_operation"))
    args = parser.parse_args()
    summary, tables = operation_study(args.snapshot)
    print((save_tables(args.output_dir, summary, tables)/"summary.json").resolve())
