"""Quarterly operating projections in whole USD for a simple nonfinancial firm."""
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from math import isfinite

from .accounting import Account, ProForma, require_balanced


@dataclass(frozen=True)
class Drivers:
    """Per-unit prices and costs in USD, units sold and quarter-end operating working capital."""

    price: float
    volume: float
    unit_cost: float
    overhead: int
    working_capital: int
    depreciation: int
    capex: int
    dividend: int
    tax_rate: float

    def __post_init__(self):
        quantities = (self.price, self.volume, self.unit_cost, self.tax_rate)
        uses = (self.overhead, self.working_capital, self.depreciation, self.capex, self.dividend)
        if (any(type(v) not in (float, int) or not isfinite(v) or v < 0 for v in quantities)
                or self.tax_rate > 1 or any(type(v) is not int or v < 0 for v in uses)):
            raise ValueError("Invalid operating assumptions")


def project(opening, drivers):
    """Return pro forma accounts. Synthetic dates are period ends, never disclosure times."""
    if not isinstance(opening, Account):
        raise ValueError("Projection requires an Account with opening operating balances")
    p = opening
    require_balanced(p)
    balances = (p.cash, p.equipment, p.retained_earnings, p.current_assets, p.equity, p.liabilities)
    if (any(v is None or not v.is_integer() for v in balances)
            or p.cash < 0 or p.current_assets < p.cash or p.current_liabilities != 0
            or p.long_debt != p.liabilities or p.short_debt != 0 or p.liabilities < 0
            or p.current_assets + p.equipment != p.assets or p.equipment < 0
            or p.period_end != _end(p.ordinal)):
        raise ValueError("Expected cash, working capital, equipment and fixed long debt")
    projected = []
    for d in drivers:
        sales = round(d.price * d.volume)
        costs = round(d.unit_cost * d.volume) + d.overhead
        ebit = sales - costs - d.depreciation
        taxes = round(max(0, ebit) * d.tax_rate)
        profit = ebit - taxes
        investment = d.working_capital - (p.current_assets - p.cash)
        cfo = profit + d.depreciation - investment
        change = cfo - d.capex - d.dividend
        cash = p.cash + change
        equipment = p.equipment - d.depreciation + d.capex
        if d.depreciation > p.equipment or cash < 0:
            raise ValueError("Insufficient opening equipment or closing cash")
        end = _end(p.ordinal + 1)
        year, q = divmod(p.ordinal + 1, 4)
        stamp = end.isoformat() + "T23:59:59Z"
        row = ProForma(
            p.symbol, f"projection-{year}Q{q+1}", year, q+1, end, stamp, stamp,
            revenue=sales, operating_income=ebit, cash_costs=costs, depreciation=d.depreciation,
            other_income=-taxes, net_income=profit, operating_cash_flow=cfo, other_operating=-investment,
            capex=d.capex, investing_cash_flow=-d.capex, dividends=d.dividend, dividends_declared=d.dividend,
            financing_cash_flow=-d.dividend, cash_change=change, cash=cash, currency_effect=0,
            assets=cash + d.working_capital + equipment, current_assets=cash + d.working_capital,
            equipment=equipment, liabilities=p.liabilities, current_liabilities=0, short_debt=0,
            long_debt=p.long_debt, equity=p.equity + profit - d.dividend,
            retained_earnings=p.retained_earnings + profit - d.dividend,
            other_investing=0, other_financing=0, other_equipment=0, other_retained=0, other_equity=0,
        )
        if None in require_balanced(row, p).values():
            raise ValueError("Incomplete projection")
        projected.append(row)
        p = row
    return projected


def _end(ordinal):
    year, quarter = divmod(ordinal, 4)
    month = (quarter + 1) * 3
    return date(year, month, monthrange(year, month)[1])
