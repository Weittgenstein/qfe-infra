"""Compare fixed and reactive execution in two distinct synthetic markets."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.microstructure.interactive import book_study
from qfe_infra.microstructure.population import population_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["book", "population", "all"], default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/interactive"))
    args = parser.parse_args()
    summary, tables = {}, {}
    for name, study in [("book", book_study), ("population", population_study)]:
        if args.study in (name, "all"):
            summary[name], frames = study()
            tables.update({f"{name}_{k}": v for k, v in frames.items()})
    print((save_tables(args.output_dir, summary, tables)/"summary.json").resolve())


if __name__ == "__main__":
    main()
