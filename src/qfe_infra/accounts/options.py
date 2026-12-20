"""Exact USD European option lifecycle with an independently auditable equity hedge."""
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from types import MappingProxyType
from typing import Literal, Mapping

import pandas as pd

from ..datasets.models import identifier, price, session_date
from ..event import OrderEvent
from .audit import reconcile_equities
from .common import ZERO, Execution, check, dollars, validate_order
from .equity import EquityStatement, Policy, Session, replay_equities


@dataclass(frozen=True, kw_only=True)
class EuropeanSeries:
    symbol: str
    underlying: str
    kind: Literal["call", "put"]
    strike: Decimal
    multiplier: int
    expiry: date
    settlement: date
    delivery: Literal["physical", "cash"]

    def __post_init__(self):
        if identifier(self.symbol) == identifier(self.underlying):
            raise ValueError("Series and underlying must be distinct")
        if self.kind not in ("call", "put") or self.delivery not in ("physical", "cash"):
            raise ValueError("Expected European call or put and explicit delivery")
        if type(self.multiplier) is not int or self.multiplier <= 0:
            raise ValueError("Expected positive integer contract multiplier")
        if session_date(self.settlement) < session_date(self.expiry):
            raise ValueError("Settlement precedes expiry")
        object.__setattr__(self, "strike", price(dollars(self.strike)))


@dataclass(frozen=True)
class Delivery:
    """Signed changes to account cash and stock, before settlement fees."""
    cash: Decimal = ZERO
    shares: int = 0


@dataclass(frozen=True)
class OptionStatement:
    day: date
    hedge: EquityStatement
    fill: Execution | None
    premium: Decimal
    fees: Decimal
    contracts: int
    mark: Decimal | None
    decision: Literal["exercise", "assignment", "expire"] | None
    pending: Delivery
    delivered: Delivery
    cash: Decimal
    shares: int
    nav: Decimal


@dataclass(frozen=True, kw_only=True)
class OptionBook:
    """One fixed series, predeclared stock hedges and raw execution and closing inputs."""
    series: EuropeanSeries
    sessions: tuple[Session, ...]
    opening: OrderEvent
    premium: Decimal
    marks: Mapping[date, Decimal]
    capital: Decimal
    hedges: tuple[OrderEvent, ...] = ()
    policy: Policy = Policy()
    entry_fee: Decimal = ZERO
    settlement_fee: Decimal = ZERO

    def __post_init__(self):
        s = self.series
        sessions, hedges = tuple(self.sessions), tuple(self.hedges)
        days = [session.day for session in sessions]
        if (len(days) < 3 or days != sorted(set(days)) or days[-1] != s.settlement
                or days[1] >= s.expiry or s.expiry not in days
                or any(set(session.closes) != {s.underlying} for session in sessions)):
            raise ValueError("Supply one underlying from decision close through expiry and delivery")
        validate_order(self.opening)
        if self.opening.datetime != pd.Timestamp(days[0], tz="UTC") or self.opening.symbol != s.symbol:
            raise ValueError("Expected series order at first close")
        for order in hedges:
            validate_order(order)
            if (order.symbol != s.underlying or order.order_id == self.opening.order_id
                    or order.datetime.date() >= s.expiry):
                raise ValueError("Invalid hedge order")
        if set(self.marks) != {day for day in days[1:] if day < s.expiry}:
            raise ValueError("Expected one close mark per live option session")
        object.__setattr__(self, "sessions", sessions)
        object.__setattr__(self, "hedges", hedges)
        marks = {session_date(k): dollars(v) for k, v in self.marks.items()}
        object.__setattr__(self, "marks", MappingProxyType(marks))
        for key in ("premium", "capital"):
            object.__setattr__(self, key, price(dollars(getattr(self, key))))
        for key in ("entry_fee", "settlement_fee"):
            object.__setattr__(self, key, dollars(getattr(self, key)))


def _funded(hedge, cash, shares, session, book):
    series = book.series
    if hedge.working or hedge.liquidating:
        raise ValueError("Unresolved hedge at delivery")
    if cash < 0 or shares < -session.short_limits.get(series.underlying, 0):
        raise ValueError("Insufficient settlement cash or stock loan")
    value = shares*session.closes[series.underlying]
    if cash+value < abs(value)*book.policy.initial:
        raise ValueError("Insufficient margin on delivered inventory")


def replay_option(book: OptionBook) -> tuple[OptionStatement, ...]:
    """Open once at the next quoted option open. Stop on the delivery date."""
    with localcontext() as ctx:
        ctx.prec = 96
        return tuple(_replay(book))


def _replay(book):
    s, order = book.series, book.opening
    sessions = book.sessions[1:]
    fill = Execution(sessions[0].day, order, 1, order.quantity, book.premium, order.quantity*book.entry_fee)
    units = fill.signed*s.multiplier
    premium = -units*fill.price
    initial = book.capital + premium - fill.fee
    hedges = replay_equities(sessions, book.hedges, capital=initial, policy=book.policy)
    pending = Delivery()
    for i, (session, hedge) in enumerate(zip(sessions, hedges, strict=True)):
        day = session.day
        spot = session.closes[s.underlying]
        fees = fill.fee if i == 0 else ZERO
        decision, delivered = None, Delivery()
        if day == s.expiry:
            direction = 1 if s.kind == "call" else -1
            intrinsic = direction*(spot-s.strike)
            decision = "expire"
            if intrinsic > 0:
                decision = "exercise" if units > 0 else "assignment"
                if s.delivery == "physical":
                    shares = units*direction
                    pending = Delivery(-s.strike*shares, shares)
                else:
                    pending = Delivery(units*intrinsic)
        if day == s.settlement and pending != Delivery():
            delivered, pending = pending, Delivery()
            fees = order.quantity*book.settlement_fee
        cash = hedge.balance.cash + delivered.cash - (fees if day == s.settlement else ZERO)
        shares = dict(hedge.positions).get(s.underlying, 0) + delivered.shares
        if day == s.settlement:
            _funded(hedge, cash, shares, session, book)
        mark = book.marks.get(day)
        nav = cash + shares*spot + pending.cash + pending.shares*spot + units*(mark or ZERO)
        yield OptionStatement(day, hedge, fill if i == 0 else None, premium if i == 0 else ZERO,
                              fees, fill.signed if day < s.expiry else 0, mark, decision,
                              pending, delivered, cash, shares, nav)


def reconcile_option(statements, book: OptionBook):
    """Audit hedge fills separately and value exercise from payoff plus post-expiry stock P&L."""
    with localcontext() as ctx:
        ctx.prec = 96
        return _audit(tuple(statements), book)


def _audit(rows, book):
    s, order = book.series, book.opening
    sessions = book.sessions[1:]
    n = order.quantity if order.direction == "BUY" else -order.quantity
    units = n*s.multiplier
    paid = order.quantity*book.entry_fee
    flow = -book.premium*units
    fill = Execution(sessions[0].day, order, 1, abs(n), book.premium, paid)
    reconcile_equities([r.hedge for r in rows], sessions, book.hedges,
                       capital=book.capital+flow-paid, policy=book.policy)
    expiry_spot = next(a.closes[s.underlying] for a in sessions if a.day == s.expiry)
    spread = expiry_spot-s.strike if s.kind == "call" else s.strike-expiry_spot
    payoff = units*max(spread, ZERO)
    stock = 0
    if payoff and s.delivery == "physical":
        stock = units if s.kind == "call" else -units
    transfer = Delivery(payoff-stock*expiry_spot, stock)
    decision = ("exercise" if n > 0 else "assignment") if payoff else "expire"
    cash, shares = book.capital, 0
    for i, (row, session) in enumerate(zip(rows, sessions, strict=True)):
        day = session.day
        last = day == s.settlement
        spot = session.closes[s.underlying]
        hedge = row.hedge
        check(day == row.day == hedge.day, "session")
        check(row.fill == (None if i else fill) and row.premium == (ZERO if i else flow), "premium")
        check(row.contracts == (n if day < s.expiry else 0) and row.mark == book.marks.get(day), "option")
        check(row.decision == (decision if day == s.expiry else None), "expiry")
        check(row.pending == (transfer if s.expiry <= day < s.settlement else Delivery()), "pending")
        check(row.delivered == (transfer if last else Delivery()), "delivery")
        fee = paid if not i else ZERO
        if last and payoff:
            fee += abs(n)*book.settlement_fee
        check(row.fees == fee, "fees")
        cash += row.premium - fee - hedge.interest - hedge.borrow_fee
        for trade in hedge.fills:
            cash -= trade.signed*trade.price + trade.fee
            shares += trade.signed
        if last:
            cash += transfer.cash
            shares += stock
            _funded(hedge, cash, shares, session, book)
        check((row.cash, row.shares) == (cash, shares), "balances")
        value = (units*book.marks[day] if day < s.expiry
                 else payoff+stock*(spot-expiry_spot)-(fee if last else ZERO))
        check(row.nav == hedge.balance.nav+value, "NAV")
    return True
