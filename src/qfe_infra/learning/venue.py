"""Paired finite-market evaluation on fresh Phase 20B continuous trading sessions."""
from math import log

import numpy as np
import pandas as pd

from ..microstructure.venue import Latency, Timer, simulate


MID, PERIODS, FEE = 100, 4, 1
TRAIN_PATHS, TEST_PATHS = 48, 64
ZERO = Latency(0, 0, 0)


def stage(background, limits, outbound):
    """Quotes relative to MID. Everyone receives private replies by the round cutoff."""
    run = simulate(dict(depth=ZERO, flow=ZERO, agent=Latency(outbound, 1, 1)), background,
                   timers=[Timer(2, "agent", lambda _: limits)], mark=MID, fee=FEE)
    if (any(r.receive_ns > 10 for r in run.responses)
            or any(r.kind in ("duplicate_id", "self_trade_prevented") for r in run.responses)):
        raise ArithmeticError("Invalid stage or late confirmation")
    account = run.accounts["agent"]
    return account["position"], account["cash"], account["fees"]


def compare(rows, baseline, metric, fields, *, risk=None):
    """Pair paths with a common benchmark. Keep policy-seed and market uncertainty separate."""
    data = pd.DataFrame(rows)
    ref = data[data.rule == baseline].set_index(["scenario", "path"])[metric]
    data["difference"] = data[metric]-ref.reindex(pd.MultiIndex.from_frame(data[["scenario", "path"]])).to_numpy()
    if data.difference.isna().any():
        raise ArithmeticError("Missing paired baseline")
    summaries = []
    for (scenario, name, seed), block in data.groupby(["scenario", "rule", "seed"]):
        if sorted(block.path) != list(range(TEST_PATHS)):
            raise ArithmeticError("Unmatched paths")
        row = dict(scenario=scenario, rule=name, seed=int(seed), **block[fields].mean().to_dict(),
                   path_se=block[metric].sem(), paired_gap=block.difference.mean(), paired_se=block.difference.sem())
        if risk is not None:
            row["certainty_equivalent"] = -log(np.exp(-risk*block[metric]).mean())/risk
        summaries.append(row)
    learned = pd.DataFrame([row for row in summaries if row["rule"] == "learned"])
    dispersion = learned.groupby("scenario")[metric].std().to_dict()
    return dict(by_seed=summaries, seed_sd=dispersion), data
