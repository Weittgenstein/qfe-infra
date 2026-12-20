"""Independent verification of exported results. Run with python -I -S."""

import argparse
import json
from collections import Counter
from datetime import datetime
from itertools import product
from math import isclose
from pathlib import Path
from statistics import fmean, pstdev


def check(value, label):
    if not value:
        raise ValueError(label)


def accounts(row):
    a, b, d = row["opening"], row["statement"], row["assumptions"]
    check(row["origin"][:10] < row["target"] == b["period_end"], "forecast timing")
    check(a["assets"] == a["liabilities"] + a["equity"], "opening ledger")
    check(row["units"] == row["opening_units"] + d["output"] - d["deliveries"] >= 0, "inventory units")
    check(
        row["orders"] == row["backlog"] + d["orders"] - d["cancellations"] - d["deliveries"] >= 0, "backlog"
    )
    sold = row["opening_inventory"] + d["output"] * d["unit_cost"] - row["inventory"]
    check(
        b["assets"]
        == b["liabilities"] + b["equity"]
        == b["cash"] + row["inventory"] + b["equipment"] + d["receivables"],
        "balance sheet",
    )
    check(b["revenue"] == d["price"] * d["deliveries"], "revenue")
    ebit = b["revenue"] - sold - d["depreciation"] - d["overhead"] - d["adjustment_cost"]
    interest = round((a["short_debt"] + a["long_debt"]) * d["coupon"])
    tax = round(max(0, ebit - interest) * d["tax"])
    check((interest, tax) == (row["interest"], row["tax"]), "interest and tax")
    check(a["long_debt"] + d["refinance"] == b["short_debt"] + b["long_debt"], "debt")
    unlevered = b["operating_cash_flow"] + tax + interest - round(max(0, ebit) * d["tax"])
    check(row["fcff"] == unlevered - d["capex"], "FCFF")
    check(ebit == b["operating_income"] and b["net_income"] == ebit - row["tax"] - row["interest"], "income")
    change = b["operating_cash_flow"] - d["capex"] + d["refinance"] - a["short_debt"]
    check(change == row["fcfe"] == b["cash"] - a["cash"] + d["dividend"], "cash")
    check(b["equity"] == a["equity"] + b["net_income"] - d["dividend"], "equity")


def cash_flow_scores(report):
    facts = {(x["symbol"], x["target"]): x for x in report["disclosures"]}
    check(len(facts) == len(report["disclosures"]), "ambiguous first release")
    for forecast, result in zip(report["forecasts"], report["cfo_scores"], strict=True):
        for key in ("origin", "target", "symbol", "method", "information"):
            check(forecast[key] == result[key], "forecast identity")
        fact = facts.get((forecast["symbol"], forecast["target"]))
        status, error, source = "pending", None, None
        if fact:
            check(forecast["origin"] < fact["known_at"] <= report["end"], "disclosure time")
            source = fact["source"]
            status = "missing" if fact["cfo"] is None else "scored"
            if status == "scored":
                error = forecast["statement"]["operating_cash_flow"] - fact["cfo"]
        check((status, error, source) == (result["status"], result["error"], result["source"]), "CFO score")


def quantile(ordered, q):
    k, w = divmod((len(ordered) - 1) * q, 1)
    return ordered[int(k)] * (1 - w) + ordered[int(k) + 1] * w


def forecasts(report):
    """Verify equally weighted moments and scores against subsequent opening and closing marks."""
    scores = iter(report["scores"])
    decisions = report["decisions"]
    ends = decisions[1:] + [dict(at=report["end"], prices=report["final_prices"])]
    for row, end in zip(decisions, ends, strict=True):
        if not row["paths"]:
            check(not row["components"] and not row["distributions"], "unexpected forecasts")
            continue
        stocks = sorted(row["evidence"])
        actual = [end["prices"][s] / row["open_prices"][s] - 1 for s in stocks]
        score = next(scores, None)
        check(
            score
            and score["origin"] == row["at"]
            and score["entry"] == row["entry"]
            and row["entry"] < score["maturity"] == end["at"]
            and actual == score["actual"],
            "return label",
        )
        paths = dict(row["components"])
        check(
            len(paths) == len(row["components"]) and all(len(v) == 16 for v in paths.values()),
            "component draws",
        )
        paths["ensemble"] = [p for draws in paths.values() for p in draws]
        check(paths[report["config"]["method"]] == row["paths"], "selected scenarios")
        check(paths.keys() == score["metrics"].keys() == row["distributions"].keys(), "methods")
        for name, draws in paths.items():
            series = list(zip(*draws, strict=True))
            n = len(draws)
            moments = row["distributions"][name]
            mae, crps, coverage = [], [], []
            for i, (x, y) in enumerate(zip(series, actual, strict=True)):
                mean = fmean(x)
                check(
                    isclose(mean, moments["mean"][i], rel_tol=0, abs_tol=1e-12)
                    and isclose(pstdev(x), moments["risk"][i], rel_tol=0, abs_tol=1e-12),
                    "return distribution",
                )
                for j, z in enumerate(series):
                    cov = fmean(a * b for a, b in zip(x, z)) - mean * fmean(z)
                    check(
                        isclose(cov, moments["covariance"][i][j], rel_tol=0, abs_tol=1e-12),
                        "return covariance",
                    )
                mae.append(abs(mean - y))
                # The return scorer uses order statistics. Sum pairwise distances here.
                crps.append(fmean(abs(a - y) for a in x) - 0.5 * fmean(abs(a - b) for a in x for b in x))
                ordered = sorted(x)
                coverage.append(quantile(ordered, 0.1) <= y <= quantile(ordered, 0.9))
            tail = n / 10
            es = -sum(r * min(1, max(0, tail - i)) for i, r in enumerate(sorted(map(fmean, draws)))) / tail
            metrics = dict(mae=fmean(mae), crps=fmean(crps), coverage=fmean(coverage), es=es)
            for key, value in metrics.items():
                check(isclose(value, score["metrics"][name][key], rel_tol=0, abs_tol=1e-12), "return score")
    check(next(scores, None) is None, "extra return labels")


def allocation(row, mode):
    if not row["paths"]:
        check(row["action"] == "ABSTAIN" and not row["targets"], "no evidence")
        return
    stocks = sorted(row["evidence"])
    marks = [row["prices"][s] for s in stocks]
    nav = row["nav"]

    def loss(lots):
        cost = 3 * sum(abs(n - row["holdings"].get(s, 0)) for s, n in zip(stocks, lots))
        return sum(
            (nav - cost + sum(x * q * p for x, q, p in zip(path, lots, marks))) ** -2 for path in row["paths"]
        )

    choices = [
        [int((nav * (w * 0.1)) // p) for w, p in zip(v, marks)]
        for v in product(range(5), repeat=len(stocks))
        if sum(v) == 8
    ]
    optimal = dict(zip(stocks, min(choices, key=loss)))
    prices = row["prices"]
    (put,) = prices.keys() - set(stocks) - {"INDEX"}
    strike = int(put.split("_")[1])
    contracts = max(1, round(sum(optimal[s] * prices[s] for s in stocks) / (10 * prices["INDEX"])))
    check([p["method"] for p in row["protection"]] == ["equity", "reduce", "put"], "hedge menu")
    eligible = []
    for case in row["protection"]:
        scale = 2 if case["method"] == "reduce" else 1
        lots = {s: n // scale for s, n in optimal.items()}
        lots[put] = contracts if case["method"] == "put" else 0
        check(lots == case["targets"], "hedge base")
        fees = sum(abs(q - row["holdings"].get(s, 0)) for s, q in lots.items())
        cash = nav - fees - sum(lots[s] * prices[s] for s in stocks) - lots[put] * 10 * prices[put]
        check((cash, fees) == (case["cash"], case["fees"]), "hedge budget")
        check(prices[put] == case["premium"] == case["q_price"], "premium")
        wealth = []
        for path, index in zip(row["paths"], row["index_levels"], strict=True):
            shares = sum(lots[s] * max(1, round(prices[s] * (1 + r))) for s, r in zip(stocks, path))
            wealth.append(cash + shares + 10 * lots[put] * max(0, strike - index))
        check(wealth == case["wealth"], "hedge payoff")
        wealth.sort()
        ce = fmean(w**-2 for w in wealth) ** -0.5 if min(wealth) > 0 else 0
        check(isclose(case["ce"], ce, rel_tol=1e-12), "certainty equivalent")
        tail = len(wealth) / 10
        es = nav - sum(w * min(1, max(0, tail - i)) for i, w in enumerate(wealth)) / tail
        check(isclose(case["es"], es, rel_tol=0, abs_tol=1e-6), "tail")
        feasible = (
            cash >= 50_000 and min(wealth) > 0 and es <= 0.35 * nav and (not lots[put] or prices[put] > 0)
        )
        check(case["feasible"] == feasible, "hedge feasibility")
        if feasible and mode in ("optimal", case["method"]):
            eligible.append(case)
    best = max(eligible, key=lambda x: x["ce"], default=None)
    check(
        (best and row["targets"] == best["targets"] and row["action"] == "REBALANCE")
        or (not best and row["action"] == "ABSTAIN" and not row["targets"]),
        "hedge decision",
    )


def verify(report):
    cash, holdings, matches = report["initial"], Counter(), set()
    fees = fills = sequence = 0
    child = last = None
    decisions = report["decisions"]
    marks = {d["at"]: d["prices"] for d in decisions}
    marks[report["end"]] = report["final_prices"]
    for f in report["forecasts"]:
        accounts(f)
    cash_flow_scores(report)
    forecasts(report)
    by_date = {(f["symbol"], f["origin"]): f for f in report["forecasts"]}
    for i, e in enumerate(report["events"], 1):
        at = datetime.fromisoformat(e["at"])
        check(last is None or at >= last, "chronology")
        last = at
        kind = e["kind"]
        if kind == "decision":
            d = decisions[sequence]
            sequence += 1
            check(
                e["at"] == d["at"] < d["entry"] and d["cash"] == cash and d["holdings"] == dict(holdings),
                "decision state",
            )
            check(not d["last_label"] or d["last_label"] <= d["at"], "maturity")
            check(d["nav"] == cash + sum(q * d["prices"][s] for s, q in holdings.items()), "mark")
            for k, x in d["evidence"].items():
                f = by_date[k, d["at"]]
                check(f["information"] == d["information"], "input versions")
                check(f["fcfe"] + 3 * f["statement"]["net_income"] == x["annual_fcfe"], "annual FCFE")
                sales = f["statement"]["revenue"]
                margin = f["statement"]["operating_income"] / sales if sales else 0.0
                check(margin == x["ebit_margin"], "margin")
                news = x["channels"]
                check(
                    isclose(
                        news["base"] + news["cashflow_news"] + news["discount_news"],
                        x["valuation"],
                        abs_tol=1e-8,
                    ),
                    "valuation",
                )
            allocation(d, report["config"]["protection"])
            check(e["targets"] == dict(holdings) | d["targets"], "intent")
            remaining = {s: q - holdings[s] for s, q in d["targets"].items() if q != holdings[s]}
            check(e["approved"] == remaining and d["action"] == e["action"], "approval")
        elif kind == "submit":
            s, q = e["symbol"], e["quantity"]
            check(child is None and e["order"] == i and d["entry"] <= e["at"], "submission")
            check(remaining[s] * q > 0 and abs(q) <= abs(remaining[s]), "parent")
            child, left, symbol, limit, sent = i, q, s, e["limit"], at
        elif kind in ("fill", "expiry"):
            s, q, p = e["symbol"], e["quantity"], e["price"]
            check(e["match"] not in matches, "duplicate match")
            matches.add(e["match"])
            multiple = 10 if s.startswith("P") else 1
            if kind == "expiry":
                strike = int(s.split("_")[1])
                check(
                    holdings[s] == -q and p == max(0, strike - marks[e["at"]]["INDEX"]) and not e["fee"],
                    "settlement",
                )
            else:
                check(child == e["order"] and s == symbol and q * left > 0 and abs(q) <= abs(left), "child")
                check(sent <= datetime.fromisoformat(e["executed_at"]) <= at, "fill time")
                check((p - limit) * q <= 0 and e["fee"] == abs(q), "cost")
                fills += 1
                remaining[s] -= q
                left -= q
                if not left:
                    child = None
            fees += e["fee"]
            cash -= q * multiple * p + e["fee"]
            holdings[s] += q
            if not holdings[s]:
                del holdings[s]
        elif kind == "cancel":
            check(child == e["order"] and left == e["quantity"], "cancel")
            child = None
        else:
            check(kind == "end" and child is None and remaining == e["remaining"], "end")
        check(
            cash == e["cash"] >= 0
            and dict(holdings) == e["positions"]
            and all(v > 0 for v in holdings.values()),
            "custody",
        )
    check(sequence == len(decisions) and child is None, "incomplete replay")
    nav = cash + sum(q * report["final_prices"][s] for s, q in holdings.items())
    check(
        report["ledger"] == dict(cash=cash, positions=dict(holdings), fees=fees, fills=fills)
        and nav == report["final_nav"],
        "final balances",
    )
    return dict(nav_cents=nav, decisions=sequence, fills=fills, fees_cents=fees)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(verify(json.loads(parser.parse_args().report.read_bytes())))
