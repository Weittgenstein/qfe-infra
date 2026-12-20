"""Run a synthetic durable market and reprice a producer's three annual cash flows."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from qfe_infra.economics import transmission as tx


def durable_market():
    buyers = dict(weights=[.2, .5, .3], outside=[.3, .2, .1], sensitivity=[.017, .011, .008],
                  liquid=[20, 45, 70], debt_service=[21, 25, 44], periods=6, down_payment=.15)
    markets, plans, flows, residuals = [], [], [], []
    for rate in (.02, .08):
        prices = [120., 150., 180.]
        market = tx.financed_demand(prices, [2.4, 2.8, 3.1], rate=rate, **buyers)
        for payment, deposit, price in zip(market["payment"], market["deposit"], prices, strict=True):
            payment_pv = sum(payment/(1+rate)**t for t in range(1, buyers["periods"]+1))
            residuals.append(abs(payment_pv + deposit - price))
        markets.append(market)
        scenarios = []
        for buyers_per_year in (36, 48):
            orders = round(buyers_per_year*market["shares"][1])
            scenarios.append(tx.operations([150]*3, [108, 110, 112], [orders]*3, inventory=1,
                                            capacity=16, cash=5000., storage=1., discount=.94))
        plans.append(scenarios)
        flows.append([s["cashflow"] for s in scenarios])
    if max(residuals) > 1e-10:
        raise ValueError("Loan payments failed an independent present value check")

    # The changes in risk-free rates and required returns are separate scenario assumptions.
    weights = [.4, .6]
    rates = [[.06]*3, [.095]*3]
    news = tx.attribute(flows, rates, weights=weights, risk_free=[[.02]*3, [.05]*3])
    for label, paths, curve in zip(("base", "shocked"), flows, rates, strict=True):
        direct = 0.
        for weight, path in zip(weights, paths, strict=True):
            pv = 0.
            for payment, cost in reversed(list(zip(path, curve, strict=True))):
                pv = (pv+payment)/(1+cost)
            direct += weight*pv
        if abs(direct-news[label]) > 1e-9:
            raise ValueError("Repricing failed backward recursion")

    # Hypothetical common consumption growth in each state, separate from the credit experiment.
    t = np.arange(1, 4)
    growth = np.array([.98, 1.06])[:, None]**t
    kernel = .97**t/growth**2
    contingent = tx.claim_values(flows[0], kernel, weights=weights, cost_of_equity=.06)
    flat = tx.claim_values(flows[0], np.tile(1.06**-t, (2, 1)), weights=weights, cost_of_equity=.06)
    if abs(flat["gap"]) > 1e-9:
        raise ValueError("Matched discounting failed")
    return dict(markets=markets, loan_pv_error=max(residuals), plans=plans, repricing=news,
                consumption_kernel=contingent, matched_kernel=flat)


def financing():
    results = {}
    for line in (0, 2, 6):
        results[str(line)] = tx.markov_operations(
            [[4, 6], [5, 7]], [2, 2], [[2, 1], [5, 3]], [[.75, .25], [.2, .8]],
            state=1, periods=3, inventory=0, capacity=2, cash=3., credit=line,
            rate=.04, storage=.2, expansion_cost=1.3)
    return results


def household_scenario(snapshot, *, as_of):
    """A separate one-way CE5 experiment with one payment period and prices in goods."""
    p = snapshot.parameters
    horizon, count = p["periods"], len(p["beta"])
    common = dict(prices=[.15, .20, .28], quality=[1., 1.4, 1.7], periods=1, down_payment=.10,
                  service_share=.45, sensitivity_elasticity=-1., outside=np.zeros(count), sensitivity=1/np.array(p["young"]),
                  as_of=as_of)
    shock = p["shock"]*p["persistence"]**np.arange(horizon)
    return dict(snapshot=snapshot.digest,
                base=tx.household_market(snapshot, np.zeros(horizon), rate=.02, **common),
                policy=tx.household_market(snapshot, shock, rate=.02, **common),
                joint=tx.household_market(snapshot, shock, rate=.08, **common))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--julia", action="store_true", help="Run HANK and the dynamic pricing game")
    parser.add_argument("--hank", type=Path, help="Reuse a checked HANK model.json instead of solving CE5")
    parser.add_argument("--as-of", help="Required when --hank refers to a dated snapshot")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/transmission"))
    args = parser.parse_args(argv)
    if args.as_of and not args.hank:
        parser.error("--as-of requires --hank")
    report = dict(sample="synthetic", numpy=np.__version__, durable=durable_market(), financing=financing())
    if args.julia or args.hank:
        from qfe_infra.economics import reference
        model = (reference.load(args.hank, as_of=args.as_of, name="hank")
                 if args.hank else reference.solve("hank"))
        report["households"] = household_scenario(model, as_of=args.as_of)
    if args.julia:
        from qfe_infra.economics.industry_game import industry_game
        metadata, policy = industry_game()
        report["game"] = dict(metadata=metadata, policy=policy)
    path = args.output_dir / uuid4().hex / "summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(path.resolve())


if __name__ == "__main__":
    main()
