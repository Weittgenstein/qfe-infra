"""QFE Infra command line and offline installation check."""

import argparse
from importlib.resources import as_file, files
import json
import logging
import sys

from . import Backtest, BacktestConfig
from .strategies import BuyAndHoldStrategy, MovingAverageCrossStrategy


def main():
    if sys.argv[1:2] == ["capabilities"]:
        from .capabilities import main as explore
        return explore(sys.argv[2:], prog="qfe capabilities")
    if sys.argv[1:2] != ["demo"]:
        if sys.argv[1:2] in (["-h"], ["--help"]):
            print("Explore methods offline with 'qfe capabilities' or 'qfe capabilities search HANK'.")
            print("Run the bundled example with 'qfe demo' or supply your own CSV files below.\n")
        return backtest()

    parser = argparse.ArgumentParser(prog="qfe demo", description="Replay ten synthetic daily bars offline")
    parser.add_argument("--output-dir", help="Save reports in a new run directory")
    args = parser.parse_args(sys.argv[2:])
    with as_file(files("qfe_infra").joinpath("DEMO.csv")) as path:
        result = Backtest(BacktestConfig(csv_dir=path.parent, symbol_list=("DEMO",))).simulate_trading()
        print(json.dumps(result.metrics, indent=2, allow_nan=False))
        if args.output_dir:
            print(f"Saved to: {result.save(args.output_dir)}")


def backtest():
    parser = argparse.ArgumentParser(description="CSV event-driven cash backtest")
    parser.add_argument("--csv-dir", required=True)
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--instruments", help="JSON contract history keyed by the supplied stable IDs")
    parser.add_argument("--strategy", choices=["buyhold", "mac"], default="buyhold")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--capital", type=float, default=100000)
    parser.add_argument("--quantity", type=int, default=100)
    parser.add_argument("--lot-size", type=int, default=1)
    parser.add_argument("--periods-per-year", type=float, default=252)
    parser.add_argument("--warmup-bars", type=int, default=0)
    parser.add_argument("--short-window", type=int, default=2)
    parser.add_argument("--long-window", type=int, default=4)
    parser.add_argument("--data-format", choices=["standard", "hft"], default="standard")
    parser.add_argument("--output-dir")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)
    strategy = BuyAndHoldStrategy if args.strategy == "buyhold" else MovingAverageCrossStrategy
    params = {} if args.strategy == "buyhold" else {"short_window": args.short_window, "long_window": args.long_window}
    try:
        config = BacktestConfig(args.csv_dir, tuple(args.symbols), start_date=args.start, end_date=args.end,
                                initial_capital=args.capital, base_quantity=args.quantity, lot_size=args.lot_size,
                                periods_per_year=args.periods_per_year, warmup_bars=args.warmup_bars,
                                data_format=args.data_format)
        instruments = None
        if args.instruments is not None:
            from .instruments import InstrumentRegistry

            instruments = InstrumentRegistry.read(args.instruments)
        result = Backtest(config, strategy=strategy, strat_params_dict=params,
                          instruments=instruments).simulate_trading()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result.metrics, indent=2, allow_nan=False))
    if args.output_dir:
        print(f"Saved to: {result.save(args.output_dir)}")


if __name__ == "__main__":
    raise SystemExit(main())
