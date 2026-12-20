"""Matched interventions on a single public economic history."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from .providers import records
from .run import study
from .subscriptions import provider, renewals
from .verify import verify


def summarize(report):
    stats = verify(report)
    decisions = report["decisions"]
    nav = [d["nav"] for d in decisions] + [report["final_nav"]]
    returns = [b / a - 1 for a, b in zip(nav, nav[1:])]
    forecasts = report["scores"]
    cfo = report["cfo_scores"]
    return dict(
        stats,
        abstentions=dict(Counter(d["abstention"] for d in decisions if d["abstention"])),
        score_dates=len(forecasts),
        net_return=nav[-1] / nav[0] - 1,
        quarterly_ce=fmean((1 + r) ** -2 for r in returns) ** -0.5 - 1,
        worst_quarter=min(returns),
        unfilled=sum(d["execution"]["unfilled"] for d in decisions),
        shortfall_cents=sum(d["execution"]["shortfall"] for d in decisions),
        cfo_mae_usd=fmean(abs(x["error"]) for x in cfo if x["status"] == "scored"),
        scores={
            key: {
                metric: fmean(x["metrics"][key][metric] for x in forecasts)
                for metric in ("mae", "coverage", "crps", "es")
            }
            for key in forecasts[0]["metrics"]
        }
        if forecasts
        else {},
    )


def compare(rows, quarters, *, intervals=False):
    """Hold shocks and disclosures fixed. These are changes in the analyst's assumptions."""
    cases = {
        "baseline": {},
        "no_product_model": dict(competition=False),
        "fixed_coupon": dict(financing=False),
        "neither": dict(competition=False, financing=False),
        "factor_only": dict(method="factor"),
        "valuation": dict(method="valuation"),
        "dynamic": dict(dynamic=True),
        "reduce": dict(dynamic=True, protection="reduce"),
        "put": dict(dynamic=True, protection="put"),
        "selected": dict(dynamic=True, protection="optimal"),
        "execution": dict(dynamic=True, protection="optimal", rule="optimal"),
    }
    rows = tuple(rows)
    summary, common = {}, None
    for name, options in cases.items():
        result = study(rows, quarters=quarters, **options)
        calendar = [(r["origin"], r["actual"]) for r in result["scores"]]
        if common is not None and calendar != common:
            raise ValueError("Unmatched forecast outcomes")
        common = calendar
        summary[name] = summarize(result)
    effects = {}
    for metric in ("cfo_mae_usd", "quarterly_ce"):
        both, credit, demand, neither = [summary[k][metric] for k in list(cases)[:4]]
        effects[metric] = dict(
            product_model=(both - credit + demand - neither) / 2,
            variable_coupon=(both - demand + credit - neither) / 2,
            interaction=both - credit - demand + neither,
        )
    paired = {}
    if intervals and common and len(common) > 4:
        import pandas as pd
        from qfe_infra.econometrics import block_mean_interval

        for measure in ("crps", "mae"):
            delta = [
                r["metrics"]["ensemble"][measure] - r["metrics"]["factor"][measure] for r in result["scores"]
            ]
            paired[measure] = block_mean_interval(pd.Series(delta), block=4, seed=4201)
    second = study(provider(), quarters=16, industry=renewals)
    return dict(cases=summary, effects=effects, transfer=summarize(second), paired=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--quarters", type=int, default=36)
    parser.add_argument(
        "--intervals", action="store_true", help="Paired error intervals for dynamic operations"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            compare(records(args.archive), args.quarters, intervals=args.intervals), indent=2, allow_nan=False
        )
    )
