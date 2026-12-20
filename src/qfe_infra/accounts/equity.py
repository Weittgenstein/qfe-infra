"""Opt-in daily USD equity replay with cash loans, stock loans and forced exits."""

from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_UP, localcontext
from types import MappingProxyType
from typing import Mapping

import pandas as pd

from ..datasets.models import identifier, price, session_date
from ..event import OrderEvent
from ..universe.membership import session_label
from .common import CENT, ZERO, Execution, dollars, validate_order
from .groups import Exposure, OrderGroup, exposure


def _label(day):
    return pd.Timestamp(day, tz="UTC")


@dataclass(frozen=True)
class Session:
    """One complete daily mark vector. Missing opens block execution for that symbol."""

    day: date
    opens: Mapping[str, Decimal]
    closes: Mapping[str, Decimal]
    short_limits: Mapping[str, int] = field(default_factory=dict)
    capacity: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self):
        session_date(self.day)
        for key in ("opens", "closes"):
            quotes = {identifier(s): price(dollars(p)) for s, p in getattr(self, key).items()}
            object.__setattr__(self, key, MappingProxyType(quotes))
        if not self.closes or not self.opens.keys() <= self.closes.keys():
            raise ValueError("Require closing marks for all symbols")
        for key in ("short_limits", "capacity"):
            limits = dict(getattr(self, key))
            if not limits.keys() <= self.closes.keys() or any(type(n) is not int or n < 0 for n in limits.values()):
                raise ValueError(f"Invalid {key}")
            object.__setattr__(self, key, MappingProxyType(limits))

    @classmethod
    def from_panel(cls, panel, day, **limits):
        """Bridge fully tradable, action-free observations without rounding source quotes."""
        day = session_label(day)
        data = panel.cross_section(day)
        if not data.tradable.all() or data.div_cash.ne(0).any() or data.split_factor.ne(1).any():
            raise ValueError("Require tradable raw quotes without corporate actions")
        return cls(day.date(), data.open.map(str).to_dict(), data.close.map(str).to_dict(),
                   **limits)

    def executable(self, symbol, quantity):
        if symbol not in self.opens:
            return 0
        return min(quantity, self.capacity.get(symbol, quantity))


@dataclass(frozen=True)
class _Change:
    day: date
    order_id: str
    revision: int

    def __post_init__(self):
        session_date(self.day)
        if not isinstance(self.order_id, str) or not self.order_id or type(self.revision) is not int or self.revision < 1:
            raise ValueError("Expected order ID and positive revision")


@dataclass(frozen=True)
class Cancel(_Change):
    """Cancel unfilled shares at this close."""


@dataclass(frozen=True)
class Amend(_Change):
    """Replace the total desired quantity, retaining prior executions on the same ID."""

    quantity: int

    def __post_init__(self):
        super().__post_init__()
        if type(self.quantity) is not int or self.quantity < 1:
            raise ValueError("Expected positive amended quantity")


@dataclass(frozen=True)
class Policy:
    """Synthetic house terms, constant over the supplied history."""

    initial: Decimal = Decimal(1)
    maintenance: Decimal = ZERO
    debit_rate: Decimal = ZERO
    borrow_rate: Decimal = ZERO
    per_share: Decimal = ZERO
    minimum: Decimal = ZERO

    def __post_init__(self):
        for key in ("initial", "maintenance", "debit_rate", "borrow_rate"):
            object.__setattr__(self, key, price(getattr(self, key), allow_zero=True))
        for key in ("per_share", "minimum"):
            object.__setattr__(self, key, dollars(getattr(self, key)))
        if not 0 < self.initial <= 1 or self.maintenance > self.initial:
            raise ValueError("Require 0 <= maintenance <= initial <= 1 and positive initial")

    def commission(self, quantity):
        return max(self.minimum, quantity * self.per_share)


@dataclass(frozen=True)
class Balance:
    cash: Decimal
    long_value: Decimal
    short_value: Decimal
    debit: Decimal
    nav: Decimal
    initial: Decimal
    maintenance: Decimal
    deficit: Decimal


@dataclass(frozen=True)
class OrderState:
    order: OrderEvent
    status: str
    filled: int = 0
    paid: Decimal = ZERO
    reserved: Decimal = ZERO
    reason: str = ""
    revision: int = 1
    executions: int = 0

    @property
    def remaining(self):
        return self.order.quantity - self.filled

    @property
    def leaves(self):
        return 0 if self.status in {"FILLED", "CANCELLED", "REJECTED", "WAITING"} else self.remaining


@dataclass(frozen=True)
class EquityStatement:
    day: date
    updates: tuple[OrderState, ...]
    fills: tuple[Execution, ...]
    interest: Decimal
    borrow_fee: Decimal
    commissions: Decimal
    positions: tuple[tuple[str, int], ...]
    balance: Balance
    reserved: Decimal
    available: Decimal
    liquidating: bool
    working: tuple[OrderState, ...]
    groups: tuple[Exposure, ...]


def _balance(cash, positions, marks, policy):
    long = sum((q * marks[s] for s, q in positions.items() if q > 0), ZERO)
    short = sum((-q * marks[s] for s, q in positions.items() if q < 0), ZERO)
    gross = long + short
    nav = cash + long - short
    initial = (gross * policy.initial).quantize(CENT, ROUND_CEILING)
    maintenance = (gross * policy.maintenance).quantize(CENT, ROUND_CEILING)
    return Balance(cash, long, short, max(ZERO, short - cash), nav, initial, maintenance,
                   max(ZERO, maintenance - nav))


def _charge(amount, annual, days):
    return (amount * annual * days / 365).quantize(CENT, ROUND_HALF_UP)


def _forced(symbol, quantity, previous):
    return OrderEvent(f"forced-{previous.day}-{symbol}", "liquidation", symbol, _label(previous.day),
                      "MKT", abs(quantity), "SELL" if quantity > 0 else "BUY")


class _Account:
    def __init__(self, capital, policy):
        self.policy = policy
        self.cash = capital
        self.positions = {}
        self.pending = {}
        self.groups = []
        self.peers = {}
        self.legs = {}
        self.previous = None

    def _update(self, state):
        key = state.order.order_id
        if state.leaves:
            self.pending[key] = state
        else:
            self.pending.pop(key, None)
        self.updates.append(state)
        if key in self.peers:
            self.legs[key] = state
            if state.status in {"CANCELLED", "REJECTED"}:
                peer = self.legs[self.peers[key]]
                if peer.leaves or peer.status == "WAITING":
                    self._cancel(peer, f"leg failed: {key}")

    def _group(self, group, session, liquidating):
        self.groups.append(group)
        for leg, peer in ((group.first, group.second), (group.second, group.first)):
            if leg.symbol not in session.closes:
                raise ValueError("Group leg outside session universe")
            self.peers[leg.order_id] = peer.order_id
            self.legs[leg.order_id] = OrderState(leg, "WAITING")
        self._submit(group.first, session, liquidating)
        if group.mode == "pair" and self.legs[group.second.order_id].status == "WAITING":
            self._submit(group.second, session, liquidating)

    def _activate(self, session, liquidating):
        # A child can only be submitted at the close after the parent finishes.
        for group in self.groups:
            if (group.mode == "linked" and self.legs[group.first.order_id].status == "FILLED"
                    and self.legs[group.second.order_id].status == "WAITING"):
                self._submit(replace(group.second, datetime=_label(session.day)), session, liquidating)

    def _exposures(self, session):
        return tuple(exposure(group, self.legs[group.first.order_id], self.legs[group.second.order_id],
                              session.closes) for group in self.groups)

    def _reserved(self, exclude=None):
        return sum((v.reserved for k, v in self.pending.items() if k != exclude), ZERO)

    def _risk(self, state, marks, limits, quantity=None):
        order = state.order
        quantity = state.remaining if quantity is None else quantity
        symbol = order.symbol
        if symbol not in marks:
            return ZERO, "unknown symbol"
        old = self.positions.get(symbol, 0)
        new = old + (quantity if order.direction == "BUY" else -quantity)
        if new < min(old, 0) and -new > limits.get(symbol, 0):
            return ZERO, "stock loan unavailable"
        before = _balance(self.cash, self.positions, marks, self.policy)
        fee = self.policy.commission(state.filled + quantity) - state.paid
        change = (abs(new) - abs(old)) * marks[symbol] * self.policy.initial
        required = change.quantize(CENT, ROUND_CEILING) + fee
        reserve = max(ZERO, required)
        if before.nav - before.initial - self._reserved(order.order_id) < required:
            # Permit strictly risk-reducing exits through a gap.
            if self.policy.initial == 1 or abs(new) >= abs(old) or old * new < 0:
                return ZERO, "initial margin"
        return reserve, ""

    def _submit(self, order, session, liquidating):
        if liquidating:
            reason = "liquidation"
        elif any(s.order.symbol == order.symbol for s in self.pending.values()):
            reason = "symbol pending"
        else:
            reserve, reason = self._risk(OrderState(order, "SUBMITTED"), session.closes, session.short_limits)
        if reason:
            self._update(OrderState(order, "REJECTED", reason=reason))
        else:
            self._update(OrderState(order, "SUBMITTED", reserved=reserve))

    def _change(self, command, session):
        state = self.pending.get(command.order_id)
        if state is None and isinstance(command, Cancel):
            waiting = self.legs.get(command.order_id)
            if waiting and waiting.status == "WAITING":
                state = waiting
        if state is None or command.revision != state.revision:
            raise ValueError("Unknown, terminal or stale order revision")
        if isinstance(command, Cancel):
            self._cancel(state, "user")
            return
        if command.quantity <= state.filled:
            raise ValueError("Amended total must exceed executed shares. Cancel to stop.")
        order = replace(state.order, datetime=_label(session.day), quantity=command.quantity)
        revised = replace(state, order=order, status="REPLACED", revision=state.revision + 1)
        reserve, reason = self._risk(revised, session.closes, session.short_limits)
        if reason:
            # An unsuccessful amend leaves the original live, including its reservation.
            self.updates.append(replace(state, status="AMEND_REJECTED", reason=reason))
        else:
            self._update(replace(revised, reserved=reserve))

    def _cancel(self, state, reason):
        self._update(replace(state, status="CANCELLED", reserved=ZERO, reason=reason))

    def _fill(self, state, session, marks, quantity):
        order = state.order
        value = session.opens[order.symbol]
        total = state.filled + quantity
        paid = self.policy.commission(total)
        fill = Execution(session.day, order, state.executions + 1, quantity, value, paid - state.paid)
        self.cash -= fill.signed * value + fill.fee
        self.positions[order.symbol] = self.positions.get(order.symbol, 0) + fill.signed
        self.fills.append(fill)
        state = replace(state, status="FILLED" if total == order.quantity else "PARTIAL",
                        filled=total, executions=fill.sequence, paid=paid, reserved=ZERO)
        if state.leaves:
            reserve, _ = self._risk(state, marks, session.short_limits)
            state = replace(state, reserved=reserve)
        self._update(state)

    def _open(self, session, previous_session):
        marks = {**previous_session.closes, **session.opens}
        if self.previous.liquidating:
            for symbol, qty in sorted(self.positions.items()):
                size = session.executable(symbol, abs(qty))
                if size:
                    order = replace(_forced(symbol, qty, self.previous), quantity=size)
                    self._fill(OrderState(order, "SUBMITTED"), session, marks, size)
            return
        for key in tuple(self.pending):
            state = self.pending.get(key)
            if state is None:
                continue
            symbol = state.order.symbol
            if symbol not in session.opens:
                self._cancel(state, "no open")
                continue
            size = session.executable(symbol, state.remaining)
            if not size:
                continue
            _, reason = self._risk(state, marks, session.short_limits)
            if not reason and size < state.remaining:
                _, reason = self._risk(state, marks, session.short_limits, size)
            if reason:
                self._update(replace(state, status="CANCELLED" if state.filled else "REJECTED",
                                     reserved=ZERO, reason=reason))
            else:
                self._fill(state, session, marks, size)

    def _refresh(self, session, liquidating):
        for key in tuple(self.pending):
            state = self.pending.get(key)
            if state is None:
                continue  # Peer cancellation already released this order.
            reserve, reason = self._risk(state, session.closes, session.short_limits)
            if liquidating or reason:
                self._cancel(state, "liquidation" if liquidating else reason)
            elif reserve != state.reserved:
                self._update(replace(state, status="REPRICED", reserved=reserve))

    def step(self, session, previous_session, commands, *, at_close=None):
        self.updates, self.fills = [], []
        interest = borrow = ZERO
        if self.previous:
            last = self.previous.balance
            days = (session.day - previous_session.day).days
            interest = _charge(last.debit, self.policy.debit_rate, days)
            borrow = _charge(last.short_value, self.policy.borrow_rate, days)
            self.cash -= interest + borrow
            self._open(session, previous_session)
        balance = _balance(self.cash, self.positions, session.closes, self.policy)
        recalled = any(-q > session.short_limits.get(s, 0) for s, q in self.positions.items())
        liquidating = bool(balance.deficit or recalled or
                           (self.previous and self.previous.liquidating and any(self.positions.values())))
        self._refresh(session, liquidating)
        self._activate(session, liquidating)
        if at_close is not None:
            commands = at_close(balance, tuple(self.fills))
        for command in commands:
            if isinstance(command, OrderGroup):
                self._group(command, session, liquidating)
            elif isinstance(command, (Cancel, Amend)):
                self._change(command, session)
            else:
                self._submit(command, session, liquidating)
        reserved = self._reserved()
        self.previous = EquityStatement(
            session.day, tuple(self.updates), tuple(self.fills), interest, borrow,
            sum((f.fee for f in self.fills), ZERO),
            tuple(sorted((s, q) for s, q in self.positions.items() if q)), balance, reserved,
            balance.nav - balance.initial - reserved, liquidating, tuple(self.pending.values()),
            self._exposures(session))
        return self.previous


def _schedule(sessions, orders):
    previous = None
    timeline = {}
    for session in sessions:
        if previous and (session.day <= previous.day or session.closes.keys() != previous.closes.keys()):
            raise ValueError("Expected increasing sessions with the same closing symbols")
        timeline[_label(session.day)] = session, []
        previous = session
    if not timeline:
        raise ValueError("Expected at least one session")
    seen, groups = set(), set()
    for order in orders:
        if isinstance(order, (Cancel, Amend)):
            label = _label(order.day)
            if label not in timeline:
                raise ValueError("Change outside supplied sessions")
            timeline[label][1].append(order)
            continue
        if isinstance(order, OrderGroup):
            if order.group_id in groups:
                raise ValueError("Duplicate group ID")
            groups.add(order.group_id)
            legs = order.first, order.second
        else:
            legs = (order,)
        for leg in legs:
            validate_order(leg)
            if leg.datetime not in timeline:
                raise ValueError("Use a supplied close label")
            if leg.order_id in seen or leg.order_id.startswith("forced-"):
                raise ValueError("Duplicate or reserved order ID")
            seen.add(leg.order_id)
        timeline[legs[0].datetime][1].append(order)
    return timeline.values()


def replay_equities(sessions, orders, *, capital, policy=Policy()) -> tuple[EquityStatement, ...]:
    """Submit at UTC date labels, recheck funding and locates at subsequent raw opens."""
    with localcontext() as ctx:
        ctx.prec = 96
        account = _Account(price(dollars(capital)), policy)
        results = []
        previous = None
        for session, commands in _schedule(sessions, orders):
            results.append(account.step(session, previous, commands))
            previous = session
        return tuple(results)
