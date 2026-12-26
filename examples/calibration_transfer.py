"""Change a household balance sheet and pension rule in a standalone L3 study."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qfe_infra.economics import editions
from qfe_infra.economics.calibration_transfer import Change, balance_targets, transfer_hank
from qfe_infra.economics.distributional import hank_steady
from qfe_infra.economics.heterogeneous import rouwenhorst


AS_OF = "2026-12-22T00:00Z"


def synthetic_parent():
    state = hank_steady(rouwenhorst(3, .94, .35, transitory_sd=0.))
    params = dict(model_family="distributional_hank", period="quarter",
                  rules=asdict(state.rules), annual_real_rate=(1+state.rules.rate)**4-1,
                  annual_persistence=.94**4, log_sd=.35, income_states=3,
                  pension_nodes=5, **asdict(state.preferences))
    return editions.project(
        name="synthetic-base", country="ZZ", version="1", sample="Synthetic stationary households",
        method="CE24 fit", unit="quarterly goods and log shocks",
        cutoff="2026-01-01T00:00Z", available_at="2026-01-02T00:00Z",
        sources=dict(design="CE24 example"), parameters=params, diagnostics=state.diagnostics,
        validation=state.diagnostics["clearing"], results={},
        limitations="No empirical estimation")


def study(parent, pin, *, as_of=AS_OF):
    # IDs are local to the wave. The first row cannot identify a transition.
    frame = pd.DataFrame([
        (1, 1, 1., 120., 100., 120.), (2, 1, 2., 60., 10., 8.),
        (2, 2, 2., 90., 35., 70.), (2, 3, 1., 180., 108., 228.)],
        columns=["wave", "household", "weight", "annual_income", "liquid", "locked"])
    changes = balance_targets(frame, wave=2, source="Synthetic balances in common units",
                              available_at="2026-12-21T12:00Z")
    changes["payout"] = Change(.06, "assumed", "release", "Project pension charter",
                               "Quarterly release fraction", "2026-12-21T11:00Z")
    return transfer_hank(parent, changes, .0025*.5**np.arange(8), digest=pin,
                         as_of=as_of, name="pension-alternative", country="ZZ",
                         sample="Synthetic wave 2, inherited income process", version="1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--pins", type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--as-of", default=AS_OF)
    args = parser.parse_args()
    if bool(args.parent) != bool(args.pins):
        parser.error("Supply both --parent and --pins, or neither for synthetic inputs")
    if args.parent:
        pin = json.loads(args.pins.read_bytes())["us_hank"]
        base = editions.load(args.parent, as_of=args.as_of, digest=pin, name="us_hank", country="US")
    else:
        base = synthetic_parent()
        pin = base.digest
    record = study(base, pin, as_of=args.as_of)
    if args.save:
        record.save(args.save)
    print(json.dumps(dict(parent=base.name, project=record.digest, beta=record.parameters["beta"],
                          fixed_beta=record.diagnostics["fixed_beta"],
                          attribution=record.results["attribution"]), indent=2, allow_nan=False))
