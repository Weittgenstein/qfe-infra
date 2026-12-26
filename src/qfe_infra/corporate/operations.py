"""Delivery accounting for a single pool of interchangeable products in whole USD."""
from dataclasses import dataclass
from datetime import date

import pandas as pd

from .accounting import Account, ProForma, require_balanced
from ..numeric import finite_real as _real
from ..datasets.models import instant
from ..integration import Information, Quantity

CFO = Quantity("USD", "quarter", "flow", "issuer", "nominal USD")


def _amounts(*values):
    if any(type(x) is not int or not 0 <= x < 2**53 for x in values):
        raise ValueError("Use nonnegative exact units and whole dollars")


@dataclass(frozen=True)
class Position:
    account: Account
    orders: int
    units: int
    inventory: int
    receivables: int = 0
    payables: int = 0

    def __post_init__(self):
        _amounts(self.orders, self.units, self.inventory, self.receivables, self.payables)
        a = self.account
        require_balanced(a)
        balances = a.cash, a.equipment, a.short_debt, a.long_debt
        if (any(x is None or x < 0 or not x.is_integer() for x in balances)
                or any(x is None or not x.is_integer() for x in (a.retained_earnings, a.equity))
                or a.assets != a.cash + self.receivables + self.inventory + a.equipment
                or a.current_assets != a.assets - a.equipment
                or a.liabilities != a.short_debt + a.long_debt + self.payables
                or a.current_liabilities != a.short_debt + self.payables
                or (self.units == 0 and self.inventory != 0)):
            raise ValueError("Opening balances do not match the operating ledger")


@dataclass(frozen=True, kw_only=True)
class Plan:
    """Gross orders. Pay opening short debt, then reclassify the next maturity."""
    orders: int
    cancellations: int
    output: int
    capacity: int
    deliveries: int
    price: int
    unit_cost: int
    overhead: int
    tax: float
    coupon: float
    capex: int = 0
    depreciation: int = 0
    dividend: int = 0
    receivables: int = 0
    payables: int = 0
    refinance: int = 0
    credit_limit: int = 0
    due_next: int = 0
    adjustment_cost: int = 0

    def __post_init__(self):
        _amounts(*(v for k, v in vars(self).items() if k not in ("tax", "coupon")))
        if not 0 <= _real(self.tax, "tax") <= 1 or _real(self.coupon, "coupon") < 0:
            raise ValueError("Invalid quarterly coupon or tax rate")


@dataclass(frozen=True)
class Period:
    closing: Position
    cost_of_sales: int
    interest: int
    tax: int
    fcff: int
    fcfe: int


def advance(opening: Position, plan: Plan, period_end: date) -> Period:
    """Pool inventory at average cost. Collect prior receivables and pay prior suppliers."""
    p, d = opening.account, plan
    if (type(period_end) is not date or not pd.Timestamp(p.period_end).is_quarter_end
            or period_end != (pd.Timestamp(p.period_end) + pd.offsets.QuarterEnd()).date()):
        raise ValueError("Expected the next calendar quarter end")
    orders = opening.orders + d.orders - d.cancellations - d.deliveries
    available = opening.units + d.output
    production = d.output*d.unit_cost
    pool = opening.inventory + production
    if d.output > d.capacity or orders < 0 or d.deliveries > available or d.depreciation > p.equipment:
        raise ValueError("Infeasible production, delivery or depreciation")
    # Integer nearest dollar, half up. A complete sale always consumes the entire pool.
    sold = (2*pool*d.deliveries + available)//(2*available) if available else 0
    revenue = d.deliveries*d.price
    _amounts(production, pool, revenue)
    debt = int(p.long_debt) + d.refinance
    if (d.refinance > d.credit_limit or d.due_next > debt
            or d.receivables > revenue or d.payables > production):
        raise ValueError("Infeasible financing or trade credit")
    inventory = pool - sold
    delta = (inventory + d.receivables - d.payables
             - opening.inventory - opening.receivables + opening.payables)
    costs = sold + d.overhead + d.adjustment_cost
    ebit = revenue - costs - d.depreciation
    interest = round((p.short_debt + p.long_debt)*d.coupon)
    tax = round(max(0, ebit-interest)*d.tax)
    income = ebit - interest - tax
    cfo = income + d.depreciation - delta
    receipts = revenue + opening.receivables - d.receivables
    payments = production + opening.payables - d.payables + d.overhead + d.adjustment_cost
    if receipts - payments - interest - tax != cfo:
        raise ValueError("Direct and indirect operating cash disagree")
    net_draw = d.refinance - int(p.short_debt)
    financing = net_draw - d.dividend
    change = cfo - d.capex + financing
    cash = int(p.cash) + change
    equipment = int(p.equipment) - d.depreciation + d.capex
    if cash < 0:
        raise ValueError(f"Liquidity shortfall of {-cash} USD")
    current = cash + inventory + d.receivables
    _amounts(current + equipment, debt + d.payables)
    year, q = divmod(p.ordinal+1, 4)
    stamp = period_end.isoformat() + "T23:59:59Z"
    a = ProForma(
        p.symbol, f"projection-{year}Q{q+1}", year, q+1, period_end, stamp, stamp,
        revenue=revenue, operating_income=ebit, cash_costs=costs, depreciation=d.depreciation,
        net_income=income, other_income=-interest-tax, operating_cash_flow=cfo, other_operating=-delta,
        capex=d.capex, investing_cash_flow=-d.capex, other_investing=0, financing_cash_flow=financing,
        other_financing=net_draw, cash=cash, cash_change=change, currency_effect=0,
        dividends=d.dividend, dividends_declared=d.dividend, retained_earnings=p.retained_earnings+income-d.dividend,
        assets=current+equipment, current_assets=current, equipment=equipment, liabilities=debt+d.payables,
        long_debt=debt-d.due_next, short_debt=d.due_next, current_liabilities=d.due_next+d.payables,
        equity=p.equity+income-d.dividend, other_retained=0, other_equipment=0, other_equity=0)
    if None in require_balanced(a, p).values():
        raise ValueError("Incomplete projection")
    closing = Position(a, orders, available-d.deliveries, inventory, d.receivables, d.payables)
    unlevered_tax = round(max(0, ebit)*d.tax)
    return Period(closing, sold, interest, tax, ebit-unlevered_tax+d.depreciation-delta-d.capex,
                  cfo-d.capex+net_draw)


@dataclass(frozen=True)
class Forecast:
    symbol: str
    origin: pd.Timestamp
    target: date
    information: str
    method: str
    opening: Position
    plan: Plan
    result: Period


def revise(info: Information, opening, plan, *, target, method):
    """Run at any information event. The target and the release used for scoring are separate."""
    if (opening.account.known_at > info.as_of or isinstance(opening.account, ProForma)
            or target <= info.as_of.date() or not isinstance(method, str) or not method.strip()):
        raise ValueError("Invalid forecast origin, target or assumptions")
    result = advance(opening, plan, target)
    return Forecast(opening.account.symbol, info.as_of, target, info.digest, method, opening, plan, result)


def score(forecasts, info: Information):
    """Evaluate all issued vintages on the same first accessible quarterly CFO, in USD."""
    scored, seen = [], set()
    for f in forecasts:
        key = f.symbol, f.origin, f.target, f.method
        if key in seen or instant(f.origin) > info.as_of:
            raise ValueError("Duplicate or future forecast")
        seen.add(key)
        candidates = sorted((x for x in info.history(f.symbol, "cfo", first=True)
                             if x.period_end.date() == f.target), key=lambda x: (x.known_at, x.published_at))
        actual = candidates[0] if candidates else None
        if (len(candidates) > 1 and candidates[1].known_at == actual.known_at
                and candidates[1].published_at == actual.published_at):
            raise ValueError("Ambiguous first quarterly disclosure")
        status, error = "pending", None
        if actual is not None:
            if actual.role != "observable" or actual.known_at <= f.origin:
                raise ValueError("An independent later disclosure is required")
            status = "missing" if actual.value is None else "scored"
            if actual.value is not None:
                error = f.result.closing.account.operating_cash_flow - actual.read(CFO)
        scored.append(dict(symbol=f.symbol, origin=f.origin.isoformat(), target=f.target.isoformat(),
                           method=f.method, information=f.information, status=status, error=error,
                           source=None if actual is None else actual.source))
    return scored
