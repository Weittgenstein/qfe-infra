"""Offline fixture producer. Neither the seed nor the economy is an analyst input."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from qfe_infra.integration import Observation
from .providers import write_records
from .schema import INDEX, MARKET, SCHEMA, STOCKS, calendar, next_quarter


def economy(quarters=36, seed=3401):
    """Direct receipts and cash payments. Market prices follow a separate shock process."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp("2014-12-31", tz="UTC")
    levels = dict(zip((*STOCKS, INDEX), (2700, 3200, 3800, 10000)))
    balances = [
        dict(cash=80_000_000, units=6, inventory=6 * cost, backlog=12, retained=0, receivables=0, payables=0)
        for cost in (210000, 270000, 340000)
    ]
    policy, mortgage, cycle = 0.032, 0.053, 0.0
    for t in range(quarters):
        filing, close, opening = calendar(end)
        lag = pd.Timedelta(minutes=23)
        next_shock = float(rng.choice([-0.005, -0.0025, 0.0, 0.0025, 0.005]))
        cycle = 0.5 * cycle + rng.normal(0, 0.035)
        for j, symbol in enumerate(STOCKS):
            b = balances[j]
            cost = round((210000 + 65000 * j) * (1 + 0.005 * t + rng.normal(0, 0.015)))
            price = round(cost * (1.28 + 0.05 * j + 0.3 * cycle))
            orders = max(
                2, round(18 * np.exp(cycle - (mortgage - 0.05) * (15 - 4 * j) + rng.normal(0, 0.12)))
            )
            cancellations = min(b["backlog"], int(rng.poisson(max(0.2, 1 + 50 * (mortgage - 0.05)))))
            built = max(2, min(23, orders + round((6 - b["units"]) * 0.65)))
            deliveries = max(
                1,
                min(
                    b["backlog"] + orders - cancellations,
                    built + b["units"],
                    round(16 + 0.6 * (b["backlog"] - 12) + rng.normal(0, 2)),
                ),
            )
            sales = deliveries * price
            pool = b["inventory"] + built * cost
            inventory = pool - round(pool * deliveries / (b["units"] + built))
            ar, ap = round(0.07 * sales), round(0.1 * built * cost)
            overhead = 390000 + 85000 * j
            ebit = sales - (pool - inventory) - overhead - 50000
            interest = round((policy + 0.018 + 0.004 * j) * 12_000_000 / 4)
            tax = round(0.25 * max(0, ebit - interest))
            cfo = (
                sales - ar + b["receivables"] - built * cost + ap - b["payables"] - overhead - interest - tax
            )
            b.update(
                cash=b["cash"] + cfo - 50000,
                units=b["units"] + built - deliveries,
                inventory=inventory,
                backlog=b["backlog"] + orders - cancellations - deliveries,
                retained=b["retained"] + ebit - interest - tax,
                receivables=ar,
                payables=ap,
            )
            report = dict(
                b,
                sales=sales,
                cfo=cfo,
                ebit=ebit,
                equipment=5_000_000,
                debt=12_000_000,
                maturing=2_000_000,
                shares=5_000_000,
                capacity=23,
                built=built,
                production_cost=built * cost,
                orders=orders,
                deliveries=deliveries,
                cancelled=cancellations,
            )
            for name, value in report.items():
                yield symbol, name, value, end, filing, filing + lag, f"{symbol}-{t}"
            # A survey is occasionally missing. A later correction never backfills the close.
            survey = close - pd.Timedelta(hours=1)
            leads = None if (t + j) % 9 == 0 else max(1, round(orders + rng.normal(0, 3)))
            yield symbol, "leads", leads, end, survey, survey, f"survey-{t}"
            yield symbol, "leads", orders, end, close, close + lag, f"restated-{t}"
        policy = max(0.005, 0.032 + 0.8 * (policy - 0.032) + next_shock)
        mortgage = max(0.025, 0.018 + policy + rng.normal(0, 0.003))
        announcement = close - pd.Timedelta(hours=2)
        for key, v in dict(shock=next_shock, policy=policy, mortgage=mortgage, vol=0.21 + abs(cycle)).items():
            yield MARKET, key, v, announcement, announcement, announcement + lag, f"rates-{t}"
        common = rng.normal(0.015, 0.072)
        for j, symbol in enumerate((*STOCKS, INDEX)):
            move = (
                common - 3 * next_shock
                if symbol == INDEX
                else (0.85 * common + rng.normal(0, 0.065) + cycle * 0.45 - (9 - 2 * j) * next_shock)
            )
            mid = round(levels[symbol] * np.exp(move))
            levels[symbol] = round(mid * np.exp(rng.normal(0, 0.009)))
            yield symbol, "close", mid, close, close, close, f"close-{t}"
            yield symbol, "open", levels[symbol], opening, opening, opening, f"open-{t}"
            yield symbol, "depth", int(rng.integers(350, 1600)), opening, opening, opening, f"book-{t}"
        end = next_quarter(end)


def export(path, quarters=36, seed=3401):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    data = list(economy(quarters, seed))
    write_records(
        path / "public.jsonl", (Observation(s, k, SCHEMA[k], x, p, r, a, i) for s, k, x, p, r, a, i in data)
    )
    # The second raw format is produced independently from the unnormalized disclosures.
    with (path / "tape.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow("ticker series number period release receipt accession role method".split())
        for row in reversed(data):
            writer.writerow((*row, "observable", ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--quarters", type=int, default=36)
    parser.add_argument("--seed", type=int, default=3401)
    args = parser.parse_args()
    export(args.directory, args.quarters, args.seed)
