"""Dated USD statements, linked accounting identities and a whole-dollar journal."""

from collections import Counter
from dataclasses import dataclass, fields
from datetime import date
from decimal import Decimal
from math import isfinite
from numbers import Real

from ..datasets.models import instant
from ..fundamentals import Statement
from ..fundamentals.statements import require_filing, validated


@dataclass(frozen=True)
class Account(Statement):
    """One quarterly filing. Flows are discrete, balances are closing amounts.

    Dividends, depreciation, cash costs and capital expenditures are positive
    uses. Net cash flows, currency effects and other adjustments are signed.
    A missing adjustment disables its identity. Never infer a reported zero.
    """

    cash: float | None = None
    equipment: float | None = None
    retained_earnings: float | None = None
    current_assets: float | None = None
    current_liabilities: float | None = None
    short_debt: float | None = None
    long_debt: float | None = None
    operating_income: float | None = None
    depreciation: float | None = None
    investing_cash_flow: float | None = None
    financing_cash_flow: float | None = None
    dividends: float | None = None
    currency_effect: float | None = None
    cash_costs: float | None = None
    other_income: float | None = None
    other_operating: float | None = None
    other_investing: float | None = None
    other_financing: float | None = None
    other_equipment: float | None = None
    dividends_declared: float | None = None
    other_retained: float | None = None
    other_equity: float | None = None
    # The cash flow statement may include restricted cash. The balance
    # sheet may include equity attributable to noncontrolling interests.
    cash_total: float | None = None
    cash_change: float | None = None
    total_equity: float | None = None

    def __post_init__(self):
        super().__post_init__()
        for name in EXTRA:
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (Real, Decimal)) or not isfinite(value):
                raise ValueError(f"Invalid {name}")
            if name in ("dividends", "dividends_declared", "depreciation", "cash_costs") and value < 0:
                raise ValueError(f"Use positive {name}")
            object.__setattr__(self, name, float(value))


EXTRA = tuple(f.name for f in fields(Account)[len(fields(Statement)):])


@dataclass(frozen=True)
class ProForma(Account):
    """A scenario with synthetic dates, ineligible as a filing or realized label."""

    projected = True


def _visible_filings(rows, as_of):
    cutoff = instant(as_of)
    visible = []
    for row in rows:
        require_filing(row)
        if row.known_at <= cutoff:
            visible.append(row)
    return validated(visible)


def snapshot(rows, as_of):
    """Latest published *whole* version visible per fiscal quarter, cutoff inclusive."""
    selected = {}
    for row in _visible_filings(rows, as_of):
        key = row.symbol, row.ordinal
        if key not in selected or row.published_at > selected[key].published_at:
            selected[key] = row
    return [selected[key] for key in sorted(selected)]


def _difference(left, *right):
    if left is None or None in right:
        return None
    return float(Decimal(str(left)) - sum(Decimal(str(x)) for x in right))


def _minus(value):
    return None if value is None else -value


def reconcile(current, previous=None):
    """Signed USD residuals. Return None when the identity lacks an input."""
    c, p = current, previous
    if p is not None and (p.symbol != c.symbol or p.ordinal + 1 != c.ordinal or p.period_end >= c.period_end):
        raise ValueError("Expected adjacent fiscal periods of the same issuer")
    equity = getattr(c, "total_equity", None)
    checks = {"balance_sheet": _difference(c.assets, c.liabilities, c.equity if equity is None else equity)}
    if not isinstance(c, Account):
        return checks
    flows = c.operating_cash_flow, c.investing_cash_flow, c.financing_cash_flow, c.currency_effect
    checks.update(
        operating_income=_difference(c.operating_income, c.revenue, _minus(c.cash_costs), _minus(c.depreciation)),
        net_income=_difference(c.net_income, c.operating_income, c.other_income),
        operating_cash_flow=_difference(c.operating_cash_flow, c.net_income, c.depreciation, c.other_operating),
        investing_cash_flow=_difference(c.investing_cash_flow, _minus(c.capex), c.other_investing),
        financing_cash_flow=_difference(c.financing_cash_flow, _minus(c.dividends), c.other_financing),
        cash_components=_difference(c.cash_change, *flows),
    )
    # Match cash definitions across both dates. A single missing broad
    # balance precludes substituting the narrow balance on the other side.
    broad = c.cash_total is not None or getattr(p, "cash_total", None) is not None
    opening = getattr(p, "cash_total" if broad else "cash", None)
    closing = c.cash_total if broad else c.cash
    checks.update(
        cash_roll_forward=_difference(closing, opening, *flows),
        cash_change=_difference(closing, opening, c.cash_change),
        retained_earnings=_difference(c.retained_earnings, getattr(p, "retained_earnings", None),
                                      c.net_income, _minus(c.dividends_declared), c.other_retained),
        equity=_difference(c.equity, getattr(p, "equity", None), c.net_income,
                           _minus(c.dividends_declared), c.other_equity),
        equipment=_difference(c.equipment, getattr(p, "equipment", None),
                              c.capex, _minus(c.depreciation), c.other_equipment),
    )
    return checks


def require_balanced(current, previous=None):
    residuals = reconcile(current, previous)
    failed = {name: x for name, x in residuals.items() if x is not None and x != 0}
    if failed:
        raise ValueError(f"Accounting discrepancies in {current.filing_id}: {failed}")
    return residuals


@dataclass(frozen=True)
class Transactions:
    """Collected sales, paid costs, depreciation, paid equipment and declared/paid dividend."""

    sales: int
    costs: int
    depreciation: int
    purchases: int
    dividend: int

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in vars(self).values()):
            raise ValueError("Expected nonnegative whole dollars")


def rebuild(opening, events, *, filing_id, period_end, published_at, available_at):
    """Post the benchmark transactions from scratch. No tax, interest or other activity."""
    require_balanced(opening)
    initial = (opening.cash, opening.equipment, opening.liabilities, opening.equity, opening.retained_earnings)
    if (any(x is None or not x.is_integer() for x in initial)
            or opening.cash + opening.equipment != opening.assets
            or not 0 <= events.depreciation <= opening.equipment or period_end <= opening.period_end):
        raise ValueError("Invalid benchmark opening balances, depreciation or period")
    # Debit-positive trial balance. Only equipment already in service depreciates.
    book = Counter(cash=int(opening.cash), equipment=int(opening.equipment),
                   liabilities=-int(opening.liabilities), equity=-int(opening.equity))
    flows = Counter()
    for debit, credit, amount, activity in (
        ("cash", "sales", events.sales, "operating"),
        ("expense", "cash", events.costs, "operating"),
        ("depreciation", "equipment", events.depreciation, None),
        ("equipment", "cash", events.purchases, "investing"),
        ("dividend", "cash", events.dividend, "financing"),
    ):
        book[debit] += amount
        book[credit] -= amount
        if activity:
            flows[activity] += amount if debit == "cash" else -amount
    if sum(book.values()) or book["cash"] < 0 or max(map(abs, book.values())) >= 2**53:
        raise ValueError("Unbalanced, unfunded or oversized benchmark ledger")
    income = -(book["sales"] + book["expense"] + book["depreciation"])
    retained = income - book["dividend"]
    year, quarter = divmod(opening.ordinal + 1, 4)
    result = Account(
        opening.symbol, filing_id, year, quarter + 1, period_end, published_at, available_at,
        revenue=-book["sales"], cash_costs=book["expense"], depreciation=book["depreciation"],
        operating_income=income, net_income=income, operating_cash_flow=flows["operating"],
        investing_cash_flow=flows["investing"], financing_cash_flow=flows["financing"],
        capex=events.purchases, dividends=book["dividend"], dividends_declared=book["dividend"],
        cash=book["cash"], cash_change=sum(flows.values()), equipment=book["equipment"],
        assets=book["cash"] + book["equipment"], liabilities=-book["liabilities"],
        equity=-book["equity"] + retained, retained_earnings=opening.retained_earnings + retained,
        current_assets=book["cash"], current_liabilities=0, short_debt=0, long_debt=-book["liabilities"],
        currency_effect=0, other_income=0, other_operating=0, other_investing=0, other_financing=0,
        other_equipment=0, other_retained=0, other_equity=0,
    )
    require_balanced(result, opening)
    return result


def benchmark():
    """Opening balance sheet, first filing and later reclassification of two dollars."""
    opening = Account("PLANT", "opening", 2023, 4, date(2023, 12, 31),
                      "2024-01-15T12:00Z", "2024-01-15T12:00Z",
                      cash=20, equipment=80, assets=100, liabilities=40, equity=60,
                      retained_earnings=0, current_assets=20, current_liabilities=0, short_debt=0, long_debt=40)
    end = date(2024, 3, 31)
    original = rebuild(opening, Transactions(50, 30, 5, 10, 2), filing_id="Q1",
                       period_end=end, published_at="2024-04-15T12:00Z", available_at="2024-04-15T12:00Z")
    amendment = rebuild(opening, Transactions(50, 28, 5, 12, 2), filing_id="Q1-A",
                        period_end=end, published_at="2024-05-10T12:00Z", available_at="2024-05-13T16:00Z")
    return opening, original, amendment
