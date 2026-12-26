"""Offline evaluation of a fixed GDP forecasting rule."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .._reports import save_tables
from ..datasets.macro import fred
from ..econometrics import block_mean_interval
from ..fundamentals.statements import _instant
from .nowcast import replay_nowcast

TARGET = "A191RL1Q225SBEA"
UNITS = {TARGET: "percent q/q SAAR", "INDPRO": "SA index", "PAYEMS": "SA thousands"}
SPEC = dict(target=TARGET, monthly=["INDPRO", "PAYEMS"], first_quarter="2014Q3",
            last_quarter="2024Q4", min_train=12, persistence=.6)
END = "2025-03-31T23:59:59Z"


def archived_gdp(paths, as_of=END, *, growth_only=False):
    """Require a shared vintage window extending before the first training quarter."""
    cutoff = _instant(as_of)
    expected = {TARGET} if growth_only else set(UNITS)
    start = "2014-07-01" if growth_only else "2014-06-01"
    if growth_only:
        quarter = min(pd.Period(SPEC["last_quarter"]), pd.Period(cutoff.date(), freq="Q"))
        end = str(quarter.start_time.date())
    else:
        end = min("2024-12-01", str(cutoff.date()))
    rows, sources = [], {}
    for path in paths:
        meta = json.loads((Path(path) / "manifest.json").read_text())
        params = meta["params"]
        series = params["series_id"]
        if series not in expected or series in sources:
            raise ValueError("Unexpected or duplicate macro archive")
        if (params["realtime_start"] > "2014-07-01" or params["observation_start"] > start
                or params["realtime_end"] < str(cutoff.date())
                or params["observation_end"] < end):
            raise ValueError("Incomplete archive window")
        data = fred(path, UNITS[series])
        if not data or any(r.series != series or r.source != "FRED:" + meta["sha256"] for r in data):
            raise ValueError("Missing or inconsistent series")
        rows.extend(data)
        sources[series] = dict(sha256=meta["sha256"], ingested_at=meta["ingested_at"],
                               versions=len(data), unit=UNITS[series])
    if sources.keys() != expected:
        raise ValueError("Missing macro archive")
    return rows, dict(kind="offline_fred", archives=sources)


def _metrics(scores):
    errors = scores[["error", "baseline_error"]]
    rmse = np.sqrt(errors.pow(2).mean())
    mae = errors.abs().mean()
    bounded = scores.forecast.clip(lower=-100) - scores.actual
    return dict(n=len(scores), below_floor=int((scores.forecast < -100).sum()),
                floor_rmse=float(np.sqrt(bounded.pow(2).mean())), floor_mae=float(bounded.abs().mean()),
                rmse=float(rmse.error), baseline_rmse=float(rmse.baseline_error),
                mae=float(mae.error), baseline_mae=float(mae.baseline_error))


def save_gdp_study(rows, source, root, *, as_of=END):
    cutoff = _instant(as_of)
    if cutoff > _instant(END):
        raise ValueError("Cutoff beyond the study window")
    study = replay_nowcast(rows, as_of=cutoff, **SPEC)
    scores = study.scores
    if scores.empty:
        raise ValueError("No mature out-of-sample targets")
    study.forecasts["floor_forecast"] = study.forecasts.forecast.clip(lower=-100)
    last = scores.drop_duplicates("quarter", keep="last").set_index("quarter")
    if not last.index.equals(pd.period_range("2017Q3", last.index[-1], freq="Q")):
        raise ValueError("Expected contiguous evaluation quarters from 2017Q3")
    if len(last) < 5:
        raise ValueError("Need at least five mature quarters for four-quarter blocks")
    gap = last.error.abs() - last.baseline_error.abs()
    summary = dict(source=source, rule=SPEC, as_of=cutoff.isoformat(), unit=UNITS[TARGET],
                   measure="P", frequency="quarterly", clock="provider availability",
                   forecasts=len(study.forecasts), unscored=len(study.forecasts) - len(scores),
                   target_vintage="first visible numeric release", baseline="matched expanding mean",
                   all_updates=_metrics(scores), last_per_quarter=_metrics(last),
                   first_quarter=str(last.index[0]), final_quarter=str(last.index[-1]),
                   last_mae_gap=block_mean_interval(gap, block=4, seed=14))
    return save_tables(root, summary, dict(changes=study.changes.set_index("as_of"),
                       training=study.training.set_index(["as_of", "train_quarter"]),
                       forecasts=study.forecasts.set_index("as_of"), scores=scores.set_index("as_of"),
                       last_per_quarter=last))
