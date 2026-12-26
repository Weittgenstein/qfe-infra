"""Compare frozen RBC and AR forecasts offline, with separate synthetic utility scores."""
import argparse
from pathlib import Path

from qfe_infra.reports import save_tables
from qfe_infra.economics.empirical_validation import empirical_validation_study, synthetic_archive
from qfe_infra.economics.study import END, archived_gdp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fred", type=Path, help="Local A191RL1Q225SBEA archive. Default is synthetic.")
    parser.add_argument("--as-of", default=END, help="Timezone-aware cutoff for releases and revisions")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/empirical_validation"))
    args = parser.parse_args()
    try:
        rows, source = (archived_gdp([args.fred], args.as_of, growth_only=True)
                        if args.fred else synthetic_archive())
        summary, tables = empirical_validation_study(rows, source, as_of=args.as_of)
        path = save_tables(args.output_dir, summary, tables)
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print((path/"summary.json").resolve())


if __name__ == "__main__":
    main()
