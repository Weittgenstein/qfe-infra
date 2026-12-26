"""Run the Phase 26 frozen strategy under size, cost and stock-loan stresses."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.accounts.capacity import capacity_study, read_locates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--symbols", nargs=2)
    parser.add_argument("--locates", type=Path, help="Dated terms committed through the mark")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/capacity"))
    args = parser.parse_args()
    offers = read_locates(args.locates) if args.locates else ()
    report, tables = capacity_study(args.snapshot, args.symbols, offers=offers)
    print((save_tables(args.output_dir, report, tables)/"summary.json").resolve())
