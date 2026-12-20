"""Analyst assumptions for delivery-based builders. No imports from the simulated economy."""

from dataclasses import asdict

import numpy as np

from qfe_infra.corporate.accounting import Account
from qfe_infra.corporate.operations import Plan, Position, revise
from qfe_infra.economics import reference
from qfe_infra.economics.transmission import demand, operations
from .schema import MARKET, STOCKS, SCHEMA, next_quarter


def payments(prices, rate):
    """30-year fully amortizing loan, 20% down. Annual debt service in dollars."""
    monthly = rate / 12
    factor = monthly / (-np.expm1(-360 * np.log1p(monthly))) if monthly else 1 / 360
    return prices * 0.8 * 12 * factor


def customers(prices, rate, innovation, model, cutoff):
    """One-way affordability scenario. Normalize CE5 goods and map to annual buyer income."""
    if model is None:
        income = np.array(reference.calibrate("hank")["young"])
        shift = np.zeros_like(income)
    else:
        p = model.parameters
        # Assumption: one fourth of the annual surprise is a model-period log innovation.
        impulse = [innovation * 0.25 * p["persistence"] ** j for j in range(p["periods"])]
        agents = reference.household_response(model, impulse, as_of=cutoff)
        income = np.array(agents["income"])
        shift = np.array(agents["change"]) / agents["consumption"]
    dollars = 95_000 * income / income.mean() * (1 + shift)
    service = payments(prices, rate)
    n = len(dollars)
    result = demand(
        service / 10_000,
        [1.2, 1.6, 1.9],
        weights=np.ones(n) / n,
        outside=-shift,
        sensitivity=65_000 / dollars,
        feasible=service[None, :] <= 0.30 * dollars[:, None],
    )
    return np.array(result["shares"]) * 100


def opening(info, symbol, end):
    fields = (
        "cash",
        "inventory",
        "debt",
        "equipment",
        "payables",
        "receivables",
        "retained",
        "maturing",
        "cfo",
        "sales",
        "ebit",
        "production_cost",
        "backlog",
        "units",
        "capacity",
        "deliveries",
        "orders",
        "cancelled",
        "built",
        "shares",
    )
    rows = {}
    for key in fields:
        match = info.history(symbol, key)
        if not match or match[-1].period_end != end or match[-1].value is None:
            return None
        rows[key] = match[-1]
    if len({x.source for x in rows.values()}) != 1:
        raise ValueError("Mixed filing versions")
    report = {}
    for k, x in rows.items():
        v = x.read(SCHEMA[k])
        if not v.is_integer():
            raise ValueError("Expected whole units and dollars")
        report[k] = int(v)
    r = report
    if min(r["shares"], r["deliveries"], r["sales"], r["built"]) <= 0:
        return None
    current = r["cash"] + r["receivables"] + r["inventory"]
    debt = r["debt"] + r["payables"]
    assets = current + r["equipment"]
    row = rows["cash"]
    a = Account(
        symbol,
        row.source,
        end.year,
        end.quarter,
        end.date(),
        row.published_at,
        max(x.known_at for x in rows.values()),
        cash=r["cash"],
        assets=assets,
        current_assets=current,
        equipment=r["equipment"],
        liabilities=debt,
        equity=assets - debt,
        current_liabilities=r["maturing"] + r["payables"],
        short_debt=r["maturing"],
        long_debt=r["debt"] - r["maturing"],
        retained_earnings=r["retained"],
        revenue=r["sales"],
        operating_cash_flow=r["cfo"],
        operating_income=r["ebit"],
    )
    return Position(a, r["backlog"], r["units"], r["inventory"], r["receivables"], r["payables"]), r


def rates(info):
    def last(key, initial):
        rows = info.history(MARKET, key)
        return rows[-1].read(SCHEMA[key]) if rows else initial

    return last("policy", 0.03), last("mortgage", 0.05), last("shock", 0.0)


def forecasts(info, end, *, dynamic=False, model=None, competition=True, financing=True):
    """Return a complete cross-section or decline to issue new estimates."""
    inputs = [opening(info, s, end) for s in STOCKS]
    if None in inputs:
        return {}
    policy, mortgage, surprise = rates(info)
    prices = np.array([r["sales"] / r["deliveries"] for _, r in inputs])
    orders = customers(prices, mortgage, surprise, model, info.as_of) if competition else None
    results = {}
    for j, (pos, r) in enumerate(inputs):
        symbol = pos.account.symbol
        surveys = info.history(symbol, "leads")
        leads = r["orders"]
        if surveys and surveys[-1].period_end == end and surveys[-1].value is not None:
            leads = surveys[-1].read(SCHEMA["leads"])
        estimate = 0.75 * r["orders"] + 0.25 * leads
        if competition:
            estimate = 0.6 * estimate + 0.4 * orders[j]
        gross = max(0, round(float(estimate)))
        cancellations = min(pos.orders, round(r["cancelled"] + max(0.0, mortgage - 0.05) * 40))
        # Most new contracts need construction time. Only 35% can close this quarter.
        volume = min(pos.orders - cancellations + round(0.35 * gross), 18)
        price = round(float(prices[j]))
        cost = round(r["production_cost"] / r["built"])
        coupon = (policy + 0.02) / 4 if financing else 0.0125
        cap = r["capacity"]
        output = max(0, min(cap, volume + 5 - pos.units))
        if dynamic:
            # Replan after one period. Anticipated orders beyond this quarter are a scenario.
            plan = operations(
                [price] * 2,
                [cost, round(cost * 1.01)],
                [volume, gross],
                inventory=pos.units,
                capacity=cap,
                cash=max(0, pos.account.cash - r["maturing"]),
                credit=r["maturing"] if financing else 0.0,
                storage=1000.0,
                rate=coupon,
            )
            output = int(plan["production"][0])
            volume = int(plan["deliveries"][0])
        volume = min(volume, pos.units + output)
        d = Plan(
            orders=gross,
            cancellations=cancellations,
            output=output,
            capacity=cap,
            deliveries=volume,
            price=price,
            unit_cost=cost,
            overhead=450000 + 75000 * j,
            depreciation=50000,
            capex=50000,
            receivables=round(0.07 * price * volume),
            payables=round(0.10 * cost * output),
            refinance=r["maturing"],
            credit_limit=r["maturing"],
            due_next=r["maturing"],
            tax=0.25,
            coupon=coupon,
        )
        f = revise(
            info,
            pos,
            d,
            target=next_quarter(end).date(),
            method="inventory DP" if dynamic else "buffer stock",
        )
        results[symbol] = f, r
    return results


def record(f):
    a = f.result.closing.account
    return dict(
        origin=f.origin.isoformat(),
        target=f.target.isoformat(),
        symbol=f.symbol,
        information=f.information,
        method=f.method,
        assumptions=asdict(f.plan),
        opening=f.opening.account.record(),
        statement=a.record(),
        fcff=f.result.fcff,
        fcfe=f.result.fcfe,
        units=f.result.closing.units,
        orders=f.result.closing.orders,
        interest=f.result.interest,
        tax=f.result.tax,
        inventory=f.result.closing.inventory,
        opening_inventory=f.opening.inventory,
        opening_units=f.opening.units,
        backlog=f.opening.orders,
    )
