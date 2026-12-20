"""Sequential parameter experiments; each owns a fresh Backtest and account."""

from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path
from uuid import uuid4

import pandas as pd

from .backtest import Backtest
from .result import BacktestResult, json_default


@dataclass
class GridSearchResult:
    summary: pd.DataFrame
    runs: list[BacktestResult]
    output_path: Path | None = None


def grid_search(config, strategy, parameter_grid, output_dir=None):
    names = list(parameter_grid)
    choices = [list(parameter_grid[name]) for name in names]
    if any(not options for options in choices):
        raise ValueError("parameter choices must not be empty")
    destination = None
    if output_dir is not None:
        manifest = json.dumps({"config": config.to_dict(), "strategy": strategy.__name__,
                               "parameter_grid": dict(zip(names, choices)),
                               "evaluation": "in-sample sweep; not out-of-sample validation"},
                              default=json_default, ensure_ascii=False, indent=2, allow_nan=False)
        experiment_name = "grid-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
        destination = Path(output_dir).resolve() / experiment_name
        destination.mkdir(parents=True, exist_ok=False)
        (destination / "experiment.json").write_text(manifest + "\n", encoding="utf-8")
    rows, results = [], []
    for run_number, values in enumerate(product(*choices), start=1):
        parameters = dict(zip(names, values))
        result = Backtest(config, strategy=strategy, strat_params_dict=parameters).simulate_trading()
        row = {"run_number": run_number, **{f"param.{k}": v for k, v in parameters.items()}, **result.metrics}
        if destination is not None:
            row["output_path"] = str(result.save(destination / "runs"))
        rows.append(row)
        results.append(result)
    summary = pd.DataFrame(rows)
    if destination is not None:
        summary.to_csv(destination / "summary.csv", index=False)
    return GridSearchResult(summary, results, destination)
