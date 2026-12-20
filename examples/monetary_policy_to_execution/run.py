"""Replay public observations on an isolated research host. No simulator dependency."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from qfe_infra.corporate.expectations import Sample, evaluate, predict
from qfe_infra.corporate.operations import score
from qfe_infra.economics import reference
from qfe_infra.integration import observe
from qfe_infra.investment import (
    Account,
    Intent,
    Mandate,
    Put,
    audit,
    execute,
    protect,
    put_quote,
)

from . import builders, research
from .providers import records, tape
from .schema import INDEX, MARKET, SCHEMA, STOCKS, calendar, next_quarter
from .verify import verify

SYMBOLS = (*STOCKS, INDEX)
STRIKES = range(4000, 32001, 1000)
INITIAL = 10_000_000


def contracts(end):
    expiry = calendar(next_quarter(end))[1]
    return [Put(f"P{end.year}Q{end.quarter}_{strike}", INDEX, strike, expiry, 10) for strike in STRIKES]


def decide(book, info, close, fit, indices, hedges, protection, method):
    if fit is None:
        return Intent("ABSTAIN"), [], None, []
    paths = fit["scenarios"][method]
    targets = research.allocate(book, close, paths)
    contract = min(hedges, key=lambda p: abs(p.strike - close[INDEX]))
    rate = builders.rates(info)[0]
    vol = info.history(MARKET, "vol")[-1].read(SCHEMA["vol"])
    close[contract.symbol] = put_quote(
        contract, spot=close[INDEX], as_of=info.as_of, rate=rate, volatility=vol
    )
    scenarios = research.scenarios(close, paths, indices)
    intent, choices = protect(
        book,
        targets,
        close,
        contract,
        scenarios,
        as_of=info.as_of,
        horizon=contract.expiry,
        rate=rate,
        volatility=vol,
        max_loss=0.35,
    )
    if protection != "optimal":
        row = next(x for x in choices if x["method"] == protection)
        intent = Intent("REBALANCE", row["targets"]) if row["feasible"] else Intent("ABSTAIN")
    return intent, choices, contract, [path[INDEX] for path in scenarios]


def label(pending, close, at, samples, indices, scores):
    """Host-side scoring. Only now has the previous holding period ended."""
    origin, entry, opened, features, fit = pending
    actual = [close[k] / opened[k] - 1 for k in STOCKS]
    indices.append((float(np.mean(actual)), close[INDEX] / opened[INDEX] - 1))
    if features is not None:
        samples.append(Sample(origin, entry, at, at, features, actual))
    if fit is not None:
        scores.append(
            dict(
                origin=origin.isoformat(),
                entry=entry.isoformat(),
                maturity=at.isoformat(),
                actual=actual,
                metrics={k: evaluate(p, actual) for k, p in fit["scenarios"].items()},
            )
        )


def study(
    provider,
    *,
    start="2014-12-31",
    quarters=36,
    dynamic=False,
    protection="equity",
    rule="twap",
    method="ensemble",
    model=None,
    competition=True,
    financing=True,
    tree=False,
    industry=builders.forecasts,
):
    """Host advances a predeclared calendar. Each analyst call receives only a dated view."""
    if quarters < 2 or protection not in ("equity", "reduce", "put", "optimal"):
        raise ValueError("Invalid horizon or protection policy")
    methods = dict(factor=[0], fundamentals=[0, 1, 7], valuation=[0, 1, 2, 3, 7], integrated=list(range(8)))
    if tree:
        methods["tree"] = list(range(8))
    if method not in {*methods, "ensemble"}:
        raise ValueError("Unknown model")
    rows = tuple(provider)
    dates = pd.date_range(start, periods=quarters, freq=pd.offsets.QuarterEnd(), tz="UTC")
    chains = [contracts(t) for t in dates]
    all_puts = [p for chain in chains for p in chain]
    mandate = Mandate(assets={*STOCKS, *(p.symbol for p in all_puts)}, reserve=50000)
    book = Account(INITIAL, mandate=mandate, puts=all_puts)
    samples, indices, issued, scores, decisions = [], [], [], [], []
    pending = None
    for end, chain in zip(dates, chains):
        filing, cutoff, entry = calendar(end)
        before = observe(rows, as_of=filing + pd.Timedelta(hours=1))
        info = observe(rows, as_of=cutoff)
        close = {k: research.quote(info, k, "close", cutoff) for k in SYMBOLS}
        book.expire(cutoff, close)
        if pending is not None:
            label(pending, close, cutoff, samples, indices, scores)
        nav = book.nav(close)
        if end == dates[-1]:
            break  # The final observation marks and settles the existing portfolio only.
        kwargs = dict(dynamic=dynamic, model=model, competition=competition, financing=financing)
        first = industry(before, end, **kwargs)
        latest = industry(info, end, **kwargs)
        issued.extend(f for batch in (first, latest) for f, _ in batch.values())
        outlook = {}
        if first and latest:
            for k in STOCKS:
                outlook[k] = research.value(
                    first[k], latest[k], builders.rates(before)[0], builders.rates(info)[0]
                )
        features, valuations, unavailable = research.features(info, outlook, close)
        fit = (
            None if features is None else predict(samples, features, as_of=cutoff, methods=methods, draws=16)
        )
        intent, choices, contract, levels = decide(book, info, close, fit, indices, chain, protection, method)
        distribution = {}
        if fit is not None:
            for name, paths in fit["scenarios"].items():
                distribution[name] = dict(
                    mean=paths.mean(axis=0).tolist(),
                    risk=paths.std(axis=0).tolist(),
                    covariance=np.cov(paths.T, ddof=0).tolist(),
                )
        mortgage = info.history(MARKET, "mortgage")
        order_history = info.history(STOCKS[0], "orders")
        # Pair the rates observed ahead of a quarter with its later disclosed orders.
        orders_by_end = {o.period_end: o for o in order_history}
        demand_data = []
        for m in mortgage:
            period = m.period_end.normalize() + pd.offsets.QuarterEnd()
            o = orders_by_end.get(period)
            if (
                o
                and m.known_at < o.period_end
                and m.value is not None
                and o.value is not None
                and o.value > 0
            ):
                demand_data.append((m.read(SCHEMA["mortgage"]), o.read(SCHEMA["orders"])))
        result = dict(
            at=cutoff.isoformat(),
            information=info.digest,
            prices=close,
            nav=nav,
            demand_history=demand_data,
            holdings=dict(book.positions),
            cash=book.cash,
            action=intent.action,
            targets=dict(intent.targets),
            abstention=unavailable
            or ("insufficient history" if not fit else "risk limits" if intent.action == "ABSTAIN" else None),
            paths=fit["scenarios"][method].tolist() if fit else [],
            components=[
                (name, paths.tolist()) for name, paths in fit["scenarios"].items() if name != "ensemble"
            ]
            if fit
            else [],
            index_levels=levels,
            evidence={s: asdict(x) for s, x in outlook.items()},
            valuations=valuations,
            training=len(samples),
            last_label=fit["last_label"] if fit else None,
            distributions=distribution,
            protection=choices,
        )
        # The execution host obtains a new observation prefix only after target selection.
        venue = observe(rows, as_of=entry)
        opened = {k: research.quote(venue, k, "open", entry) for k in SYMBOLS}
        depth = {k: research.quote(venue, k, "depth", entry) for k in SYMBOLS}
        if contract:
            opened[contract.symbol] = put_quote(
                contract,
                spot=opened[INDEX],
                as_of=entry,
                rate=builders.rates(info)[0],
                volatility=info.history(MARKET, "vol")[-1].value,
            )
            depth[contract.symbol] = 200
        result["execution"] = execute(
            book,
            intent,
            decision_at=cutoff,
            open_at=entry,
            close_prices=close,
            open_prices=opened,
            depth=depth,
            rule=rule,
        )
        result.update(entry=entry.isoformat(), open_prices=opened, depth=depth)
        decisions.append(result)
        pending = cutoff, entry, opened, features, fit
    ledger = audit(book)
    return dict(
        config=dict(
            start=start,
            quarters=quarters,
            dynamic=dynamic,
            method=method,
            protection=protection,
            rule=rule,
            competition=competition,
            financing=financing,
            tree=tree,
            model=model.digest if model else "reference income grid",
        ),
        initial=INITIAL,
        events=book.events,
        decisions=decisions,
        ledger=ledger,
        final_prices=close,
        end=cutoff.isoformat(),
        final_nav=nav,
        scores=scores,
        forecasts=[builders.record(f) for f in issued],
        disclosures=[
            dict(
                symbol=k,
                target=x.period_end.date().isoformat(),
                known_at=x.known_at.isoformat(),
                source=x.source,
                cfo=x.value,
            )
            for k in STOCKS
            for x in info.history(k, "cfo", first=True)
        ],
        cfo_scores=score(issued, info),
    )


def agent_task(report, root, *, paper=False, scoring=False, model=None, snapshot=None):
    from qfe_infra.integrated_mission import Brief, Outcome, evaluate

    if type(paper) is not bool or type(scoring) is not bool:
        raise PermissionError("Expected explicit Boolean grants")
    verify(report)
    row = report["decisions"][-1]
    if not row["distributions"]:
        return dict(status="unavailable", reason=row["abstention"], arms={})
    key = STOCKS[0]
    o = row["evidence"][key]
    dist = row["distributions"][report["config"]["method"]]
    brief = Brief(
        key,
        row["at"],
        row["at"],
        row["information"],
        row["prices"][key] / 100,
        o["annual_fcfe"] / o["shares"],
        o["annual_discount"],
        0.02,
        dist["mean"][0],
        dist["risk"][0],
        0.01,
        o["ebit_margin"],
        demand_history=tuple(map(tuple, row["demand_history"])),
    )
    extra = {}
    if scoring:
        expiry = report["end"]
        price = report["final_prices"][key] / 100
        extra.update(
            outcome=Outcome(
                row["entry"], row["open_prices"][key] / 100, expiry, price, expiry, capacity=row["depth"][key]
            ),
            score_as_of=expiry,
        )
    return evaluate(root, brief, paper=paper, model=model, snapshot=snapshot, **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--quarters", type=int, default=36)
    parser.add_argument("--start", default="2014-12-31")
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--tree", action="store_true")
    parser.add_argument("--model", type=Path, help="Pinned two-asset HANK artifact")
    parser.add_argument("--protection", choices=["equity", "reduce", "put", "optimal"], default="equity")
    parser.add_argument("--rule", choices=["twap", "vwap", "optimal"], default="twap")
    parser.add_argument("--agents", action="store_true")
    parser.add_argument("--gguf", type=Path, help="Optional local analyst for the agent arms")
    parser.add_argument("--paper", action="store_true")
    parser.add_argument("--score-agent", action="store_true")
    args = parser.parse_args()
    if (args.paper or args.score_agent or args.gguf) and not args.agents:
        parser.error("Specify --agents before granting separate paper or scoring permission")
    provider = tape(args.archive, SCHEMA) if args.archive.suffix == ".csv" else records(args.archive)
    model = (
        reference.load(args.model, name="hank", as_of=calendar(pd.Timestamp(args.start, tz="UTC"))[0])
        if args.model
        else None
    )
    report = study(
        provider,
        start=args.start,
        quarters=args.quarters,
        dynamic=args.dynamic,
        tree=args.tree,
        protection=args.protection,
        rule=args.rule,
        model=model,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    if args.agents:
        from qfe_infra.qah import LocalModel

        planner = LocalModel(args.gguf) if args.gguf else None
        report["agents"] = agent_task(
            report,
            args.output / "missions",
            paper=args.paper,
            scoring=args.score_agent,
            snapshot=args.model,
            model=planner,
        )
    path = args.output / "study.json"
    path.write_text(json.dumps(report, sort_keys=True, allow_nan=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
