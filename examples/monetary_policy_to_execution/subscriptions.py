"""Small second-industry fixture. Subscriptions are billed as service is delivered."""

import math

import pandas as pd

from qfe_infra.corporate.accounting import Account
from qfe_infra.corporate.operations import Plan, Position, revise
from qfe_infra.integration import Observation, Quantity
from .schema import STOCKS, INDEX, MARKET, SCHEMA, calendar, next_quarter

CLIENTS = Quantity("customers", "quarter", "stock", "issuer", "active")
CHURN = Quantity("fraction", "quarter", "rate", "issuer", "lost customers")
FEE = Quantity("USD", "quarter", "price", "customer", "nominal USD")


def provider(periods=16):
    """Independent disclosures and market paths. No construction or mortgage inputs."""
    clients = dict.fromkeys(STOCKS, 10000)
    cash = dict.fromkeys(STOCKS, 5_000_000)
    for t, end in enumerate(
        pd.date_range("2014-12-31", freq=pd.offsets.QuarterEnd(), periods=periods, tz="UTC")
    ):
        filing, close, opening = calendar(end)
        for j, symbol in enumerate(STOCKS):
            churn, fee = 0.025 + 0.005 * j, 200 + 35 * j
            clients[symbol] += 500 - round(churn * clients[symbol])
            income = clients[symbol] * (fee - 60) - 800000
            cfo = income - round(0.25 * income)
            cash[symbol] += cfo
            for k, x, unit in [
                ("active", clients[symbol], CLIENTS),
                ("churn", churn, CHURN),
                ("fee", fee, FEE),
                ("cfo", cfo, SCHEMA["cfo"]),
                ("cash", cash[symbol], SCHEMA["cash"]),
            ]:
                yield Observation(symbol, k, unit, x, end, filing, filing, f"subscription-{t}")
        for j, symbol in enumerate((*STOCKS, INDEX)):
            mark = round(
                (1100 + 100 * j if symbol != INDEX else 10000) * (1 + 0.01 * t + 0.05 * math.cos(t + j))
            )
            for k, x, at in [("close", mark, close), ("open", mark + 2, opening), ("depth", 2400, opening)]:
                yield Observation(symbol, k, SCHEMA[k], x, at, at, at, f"{symbol}-{t}")
        yield Observation(MARKET, "vol", SCHEMA["vol"], 0.2, close, close, close, f"vol-{t}")


def renewals(info, end, **settings):
    out = {}
    for s in STOCKS:
        n = int(info.history(s, "active")[-1].read(CLIENTS))
        fee = int(info.history(s, "fee")[-1].read(FEE))
        churn = info.history(s, "churn")[-1].read(CHURN)
        row = info.history(s, "cash")[-1]
        cash = int(row.read(SCHEMA["cash"]))
        account = Account(
            s,
            row.source,
            end.year,
            end.quarter,
            end.date(),
            row.published_at,
            row.available_at,
            cash=cash,
            assets=cash,
            equity=cash,
            liabilities=0,
            current_assets=cash,
            current_liabilities=0,
            equipment=0,
            retained_earnings=cash - 5_000_000,
            short_debt=0,
            long_debt=0,
        )
        # Each renewed service unit is delivered in the same quarter. No inventory or advance billing.
        volume = n - round(n * churn) + 475
        d = Plan(
            orders=volume,
            cancellations=0,
            deliveries=volume,
            output=volume,
            capacity=50000,
            price=fee,
            unit_cost=60,
            overhead=800000,
            tax=0.25,
            coupon=0.0,
        )
        forecast = revise(
            info, Position(account, 0, 0, 0), d, target=next_quarter(end).date(), method="renewals"
        )
        out[s] = forecast, dict(shares=5_000_000, sales=n * fee, cash=cash, debt=0)
    return out
