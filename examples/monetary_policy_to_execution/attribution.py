"""Matched household and delivery interventions on one public builder archive."""

import argparse
from dataclasses import replace
import json
from math import exp, fsum
from pathlib import Path

import numpy as np
import pandas as pd

from qfe_infra.corporate.operations import advance, revise
from qfe_infra.economics import reference
from qfe_infra.economics.transmission import operations
from . import builders
from .providers import records, tape
from .run import study
from .schema import MARKET, SCHEMA, STOCKS, calendar, next_quarter
from .verify import verify


def _choices(service, income, shift, *, budget, preference):
    """Sum individual odds relative to the outside option independently of demand()."""
    totals = np.zeros(len(STOCKS))
    masks = []
    for dollars, change in zip(income, shift, strict=True):
        affordable = service <= 0.30 * dollars * (1 + change if budget else 1)
        utility_change = change if preference else 0
        scale = 65_000 / (dollars * (1 + utility_change))
        odds = [
            exp(q - scale * cost / 10_000 + utility_change) if ok else 0.0
            for cost, q, ok in zip(service, (1.2, 1.6, 1.9), affordable, strict=True)
        ]
        totals += np.array(odds) / (1 + fsum(odds))
        masks.append(affordable)
    return 100 * totals / len(income), np.array(masks)


def exposure(info, end, forecasts, model):
    """Decompose the demand mapping at a single forecast cutoff, with fixed loan terms."""
    _, mortgage, shock = builders.rates(info)
    history = info.history(MARKET, "shock")
    latest = history[-1] if history else None
    prices = np.array([forecasts[k][1]["sales"] / forecasts[k][1]["deliveries"] for k in STOCKS])
    p = model.parameters
    path = shock / 4 * p["persistence"] ** np.arange(p["periods"])
    agents = reference.household_response(model, path, as_of=info.as_of)
    income = np.array(agents["income"])
    shift = np.array(agents["change"]) / agents["consumption"]
    args = builders.payments(prices, mortgage), 95_000 * income / income.mean(), shift
    base, old = _choices(*args, budget=False, preference=False)
    budget, new = _choices(*args, budget=True, preference=False)
    utility, _ = _choices(*args, budget=False, preference=True)
    both, _ = _choices(*args, budget=True, preference=True)
    # The zero-impulse control keeps the solved household types and their normalization.
    for innovation, snapshot, expected in ((0, model, base), (shock, None, base), (shock, model, both)):
        actual = builders.customers(prices, mortgage, innovation, snapshot, info.as_of)
        if not np.allclose(actual, expected, rtol=0, atol=1e-11):
            raise ValueError("Household choice reconstruction failed")
    rows = []
    for i, symbol in enumerate(STOCKS):
        forecast, filing = forecasts[symbol]
        leads = filing["orders"]
        survey = info.history(symbol, "leads")
        if survey and survey[-1].period_end == end and survey[-1].value is not None:
            leads = survey[-1].read(SCHEMA["leads"])
        anchor = 0.75 * filing["orders"] + 0.25 * leads
        estimates = [float(0.60 * anchor + 0.40 * value[i]) for value in (base, budget, utility, both)]
        orders = [max(0, round(v)) for v in estimates]
        if orders[-1] != forecast.plan.orders:
            raise ValueError("Order reconstruction failed")
        rows.append(dict(
            origin=info.as_of.isoformat(), information=info.digest, symbol=symbol,
            shock_source=latest.source if latest else None,
            shock_known_at=latest.known_at.isoformat() if latest else None,
            shock_bp=shock * 10_000, mortgage=mortgage, impulse=float(path[0]),
            max_abs_consumption_change=float(np.max(np.abs(shift))),
            changed_types=np.flatnonzero(old[:, i] != new[:, i]).tolist(),
            buyers=[float(base[i]), float(both[i])],
            eligibility_effect=float((budget[i] - base[i] + both[i] - utility[i]) / 2),
            utility_effect=float((utility[i] - base[i] + both[i] - budget[i]) / 2),
            estimates=estimates, orders=orders,
            fresh_only=orders[-1] if latest and latest.period_end > end else orders[0],
            unblended=[round(float(base[i])), round(float(both[i]))],
        ))
    return rows


def _eligible(position, plan, fraction):
    return position.orders - plan.cancellations + round(fraction * plan.orders)


def _replan(position, plan, fraction, limit):
    """Change the current delivery opportunity only. Keep the two-period DP and financing."""
    units = _eligible(position, plan, fraction)
    if limit is not None:
        units = min(units, limit)
    result = operations(
        [plan.price] * 2,
        [plan.unit_cost, round(1.01 * plan.unit_cost)],
        [units, plan.orders],
        inventory=position.units,
        capacity=plan.capacity,
        cash=max(0, position.account.cash - plan.refinance),
        credit=plan.credit_limit,
        storage=1000.0,
        rate=plan.coupon,
    )
    output, sales = int(result["production"][0]), int(result["deliveries"][0])
    return replace(plan, output=output, deliveries=sales, receivables=round(0.07 * plan.price * sales),
                   payables=round(0.10 * plan.unit_cost * output))


def _carry(forecast, filing, limit):
    """Two further conditional periods. No subsequent filings enter this scenario."""
    pos = forecast.result.closing
    end = pd.Timestamp(forecast.target)
    path = []
    for _ in range(2):
        end = next_quarter(end)
        plan = replace(forecast.plan, orders=filing["orders"],
                       cancellations=min(pos.orders, forecast.plan.cancellations))
        plan = _replan(pos, plan, 0.35, limit)
        period = advance(pos, plan, end.date())
        if period.closing.orders != pos.orders + plan.orders - plan.cancellations - plan.deliveries:
            raise ValueError("Projected contracts do not reconcile")
        pos = period.closing
        path.append(dict(end=end.date().isoformat(), deliveries=plan.deliveries, backlog=pos.orders,
                         cfo_usd=pos.account.operating_cash_flow))
    return path


def _run(rows, model, quarters, fraction, limit):
    """The host calls each analyst with a dated information set. Keep issued plans for review."""
    decomposition, issued = [], []
    original = (fraction, limit) == (0.35, 18)

    def analyst(info, end, **options):
        batch = builders.forecasts(info, end, **options)
        if not batch:
            raise ValueError("Attribution requires complete matched issuer filings")
        if original and model is not None:
            decomposition.extend(exposure(info, end, batch, model))
        if original:
            for f, _ in batch.values():
                if f.plan != _replan(f.opening, f.plan, fraction, limit):
                    raise ValueError("Intervention does not nest the published operating policy")
        else:
            for symbol, (f, filing) in batch.items():
                plan = _replan(f.opening, f.plan, fraction, limit)
                scenario = revise(info, f.opening, plan, target=f.target, method="delivery scenario")
                batch[symbol] = scenario, filing
        issued.extend(batch.values())
        return batch

    report = study(rows, quarters=quarters, dynamic=True, protection="optimal", rule="optimal",
                   model=model, industry=analyst)
    return report, verify(report), issued, decomposition


def _pair(rows, model, quarters, fraction, limit):
    left, control, grid, _ = _run(rows, None, quarters, fraction, limit)
    right, treated, hank, decomposition = _run(rows, model, quarters, fraction, limit)
    if left["disclosures"] != right["disclosures"]:
        raise ValueError("Unmatched disclosures")
    changed, orders = [], []
    for (a, filing), (b, other) in zip(grid, hank, strict=True):
        if (a.symbol, a.origin, a.information, a.target, a.opening, filing) != (
                b.symbol, b.origin, b.information, b.target, b.opening, other):
            raise ValueError("Unmatched information sets")
        orders.append((a.origin.isoformat(), a.symbol, a.plan.orders, b.plan.orders))
        if a.plan.orders == b.plan.orders:
            if a.plan != b.plan:
                raise ValueError("Policy changed without an order change")
            continue
        pair = (a, b)
        eligible = [_eligible(f.opening, f.plan, fraction) for f in pair]
        opportunities = [min(n, limit) if limit is not None else n for n in eligible]
        changed.append(dict(
            origin=a.origin.isoformat(), symbol=a.symbol,
            orders=[f.plan.orders for f in pair], eligible=eligible, opportunities=opportunities,
            physical_ceiling=a.opening.units + a.plan.capacity,
            deliveries=[f.plan.deliveries for f in pair], production=[f.plan.output for f in pair],
            backlog=[f.result.closing.orders for f in pair],
            cfo_usd=[f.result.closing.account.operating_cash_flow for f in pair],
            fcfe_usd=[f.result.fcfe for f in pair],
        ))
        if decomposition:
            changed[-1]["carry"] = {
                name: [_carry(f, filing, cap) for f in pair]
                for name, cap in (("capped", 18), ("uncapped", None))
            }
    decisions = list(zip(left["decisions"], right["decisions"], strict=True))
    if any((a["at"], a["information"], a["open_prices"]) != (b["at"], b["information"], b["open_prices"])
           for a, b in decisions):
        raise ValueError("Unmatched decision calendar or prices")
    targets = [a["at"] for a, b in decisions if a["targets"] != b["targets"]]
    paths = [a["at"] for a, b in decisions if a["paths"] != b["paths"]]
    return dict(
        fraction=fraction, limit=limit, grid=control, hank=treated, forecasts=len(grid), changed=changed,
        changed_cfo_scores=sum(a["error"] != b["error"]
                               for a, b in zip(left["cfo_scores"], right["cfo_scores"], strict=True)),
        changed_valuations=sum(a["evidence"][s]["valuation"] != b["evidence"][s]["valuation"]
                               for a, b in decisions for s in STOCKS),
        changed_revisions=sum(a["evidence"][s]["revision"] != b["evidence"][s]["revision"]
                              for a, b in decisions for s in STOCKS),
        changed_return_panels=len(paths), first_changed_panel=next(iter(paths), None),
        changed_targets=len(targets), first_changed_target=next(iter(targets), None),
        identical_events=left["events"] == right["events"],
        identical_return_scores=left["scores"] == right["scores"],
        identical_balances=left["ledger"] == right["ledger"],
    ), decomposition, orders


def attribute(provider, model, *, quarters=36):
    """Run a matched 2 x 2 x 2 design with the original reference calibration."""
    model.check(name="hank", parameters=reference.calibrate("hank"),
                as_of=calendar(pd.Timestamp("2014-12-31", tz="UTC"))[0])
    rows = tuple(provider)
    cases = {}
    for name, fraction, limit in (
        ("published", 0.35, 18), ("uncapped", 0.35, None),
        ("immediate", 1.0, 18), ("immediate_uncapped", 1.0, None),
    ):
        cases[name], trace, orders = _pair(rows, model, quarters, fraction, limit)
        if name == "published":
            mapping = trace
        if orders != [(r["origin"], r["symbol"], r["orders"][0], r["orders"][-1]) for r in mapping]:
            raise ValueError("Delivery intervention changed order inputs")
    moved = [r for r in mapping if r["orders"][0] != r["orders"][-1]]
    counts = dict(
        exposed=sum(r["shock_bp"] != 0 for r in mapping),
        changed_buyers=sum(abs(r["buyers"][0] - r["buyers"][1]) > 1e-10 for r in mapping),
        changed_choice_sets=sum(bool(r["changed_types"]) for r in mapping),
        changed_orders=len(moved),
        distinct_shocks=len({(r["shock_source"], r["shock_known_at"]) for r in moved}),
        eligibility_only=sum(r["orders"][0] != r["orders"][1] for r in mapping),
        utility_only=sum(r["orders"][0] != r["orders"][2] for r in mapping),
        fresh_only=sum(r["orders"][0] != r["fresh_only"] for r in mapping),
        unblended=sum(r["unblended"][0] != r["unblended"][1] for r in mapping),
    )
    return dict(model=model.digest, quarters=quarters, counts=counts, cases=cases, mapping=mapping)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    loaded = reference.load(args.model, name="hank", parameters=reference.calibrate("hank"),
                            as_of=calendar(pd.Timestamp("2014-12-31", tz="UTC"))[0])
    source = tape(args.archive, SCHEMA) if args.archive.suffix == ".csv" else records(args.archive)
    print(json.dumps(attribute(source, loaded), indent=2, allow_nan=False))
