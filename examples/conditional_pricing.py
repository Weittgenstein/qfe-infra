"""Compare conditional prices on a fixed French archive or simulate risk price recovery."""
import argparse
from pathlib import Path

from qfe_infra._reports import save_tables
from qfe_infra.asset_pricing.conditional import DEFAULT, Design, price_recovery, us_pricing
from qfe_infra.asset_pricing.french import read_french


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--french", type=Path)
    parser.add_argument("--draws", type=int)
    parser.add_argument("--block", type=int)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/conditional_pricing"))
    args = parser.parse_args()
    if args.french:
        design = Design(draws=DEFAULT.draws if args.draws is None else args.draws,
                        block=DEFAULT.block if args.block is None else args.block, seed=DEFAULT.seed)
        study = us_pricing(read_french(args.french), design=design)
        destination = save_tables(args.output_dir, study.summary, study.tables)
    else:
        if args.block is not None:
            parser.error("--block requires --french")
        draws = 99 if args.draws is None else args.draws
        paths = price_recovery(runs=args.runs, draws=draws)
        stats = paths.groupby(["dispersion", "noise", "omitted"]).agg(
            coverage=("covered", "mean"), bias=("error", "mean"), mean_width=("width", "mean"))
        summary = dict(kind="synthetic", seed=4602, runs=args.runs, draws=draws,
                       style_price=.003, cases=stats.reset_index().to_dict(orient="records"))
        destination = save_tables(args.output_dir, summary, dict(paths=paths))
    print((destination / "summary.json").resolve())


if __name__ == "__main__":
    main()
