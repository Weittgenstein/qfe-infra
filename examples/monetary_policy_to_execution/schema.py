"""The project's public data dictionary. All dates use a synthetic weekday calendar."""

import pandas as pd

from qfe_infra.integration import Quantity

STOCKS = ("ASH", "BAY", "CEDAR")
INDEX = "INDEX"
MARKET = "ECON"
MONEY = Quantity("USD", "quarter", "stock", "issuer", "nominal USD")
FLOW = Quantity("USD", "quarter", "flow", "issuer", "nominal USD")
HOMES = Quantity("units", "quarter", "stock", "issuer", "physical")
SALES = Quantity("units", "quarter", "flow", "issuer", "physical")
RATE = Quantity("decimal", "year", "rate", "market", "nominal")
PRICE = Quantity("cent", "event", "price", "unit", "nominal USD")
SCHEMA = {
    **dict.fromkeys(
        ("cash", "inventory", "debt", "equipment", "payables", "receivables", "retained", "maturing"), MONEY
    ),
    **dict.fromkeys(("cfo", "sales", "ebit", "production_cost"), FLOW),
    **dict.fromkeys(("backlog", "units", "capacity"), HOMES),
    **dict.fromkeys(("deliveries", "orders", "cancelled", "built", "leads"), SALES),
    **dict.fromkeys(("mortgage", "policy", "shock", "vol"), RATE),
    **dict.fromkeys(("close", "open"), PRICE),
    "shares": Quantity("shares", "quarter", "stock", "issuer", "basic"),
    "depth": Quantity("lots", "event", "stock", "security", "executable"),
}


def calendar(end):
    filing = end + pd.offsets.BDay(15) + pd.Timedelta(hours=18)
    close = end + pd.offsets.BDay(25) + pd.Timedelta(hours=21)
    opening = close.normalize() + pd.offsets.BDay() + pd.Timedelta(hours=14, minutes=30)
    return filing, close, opening


def next_quarter(end):
    return end + pd.offsets.QuarterEnd()
