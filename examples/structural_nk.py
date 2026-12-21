"""Compare a three-shock New Keynesian filter with a frozen VAR(1)."""
import argparse
from dataclasses import replace

import pandas as pd

from qfe_infra._reports import save_tables
from qfe_infra.economics.structural_nk import (
    NK, OBSERVABLES, compare_forecasts, conditioning_error, impulse_error, us_nk,
)


def synthetic():
    model = NK()
    system = model.solve()
    rows = system.simulate(periods=120, seed=2301)
    alternatives = [model, replace(model, persistence=(.2, .4, .1)),
                    replace(model, scale=(.3, .05, .35))]
    posterior, scores = compare_forecasts(rows, train=96, candidates=alternatives)
    summary = dict(case="synthetic", train=96, evaluation=24,
                   probabilities=posterior.probabilities.tolist(),
                   impulse_error=impulse_error(system), dense=conditioning_error(system, rows[:12]))
    tables = {name: pd.DataFrame(x, columns=OBSERVABLES) for name, x in scores.items()}
    tables["outcomes"] = pd.DataFrame(rows[96:], columns=OBSERVABLES)
    return summary, tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="Local FRED archive root for the US exercise")
    parser.add_argument("--as-of", help="Timezone-aware local availability cutoff")
    parser.add_argument("--output-dir", default="outputs/structural_nk")
    args = parser.parse_args()
    if (args.root is None) != (args.as_of is None):
        parser.error("--root and --as-of must be supplied together")
    result = (us_nk(args.root, as_of=args.as_of), {}) if args.root else synthetic()
    print(save_tables(args.output_dir, *result) / "summary.json")
