"""Pure, long-only settlement of one admitted paper tick in integer USD atoms."""
from typing import Annotated, Literal

from pydantic import Field, model_validator

from ..datasets.models import identifier
from .broker import _commission
from .contract import Conflict, Message, Positive, Signed, Symbol, Token, _symbols
from .market import CENT, Price, Proceeds, Tick


Nonnegative = Annotated[int, Field(ge=0)]


def commission(signed: int) -> int:
    """Phase 22 commission schedule, converted once from cents to atoms."""
    if type(signed) is not int:
        raise ValueError("Expected a whole number of shares")
    return _commission(signed)*CENT if signed else 0


class Balance(Message):
    cash: Nonnegative
    positions: tuple[tuple[Symbol, Positive], ...] = ()
    marks: tuple[tuple[Symbol, Price], ...] = ()
    fees: Nonnegative = 0
    exits: tuple[tuple[Symbol, Proceeds | None], ...] = ()

    @model_validator(mode="after")
    def consistent(self):
        held = set(_symbols(self.positions))
        prices = set(_symbols(self.marks))
        _symbols(self.exits)
        for symbol, proceeds in self.exits:
            if symbol in prices or (symbol in held and proceeds is not None):
                raise ValueError("An exited security cannot be quoted or held after payout")
        return self

    @property
    def nav(self) -> int | None:
        prices = dict(self.marks)
        if any(s not in prices for s, _ in self.positions):
            return None
        return self.cash+sum(q*prices[s] for s, q in self.positions)


class Ticket(Message):
    client_id: Token
    symbol: Symbol
    signed: Signed

    @model_validator(mode="after")
    def valid(self):
        identifier(self.symbol)
        if not self.signed:
            raise ValueError("Zero order")
        return self


class Notice(Message):
    """Signed deltas to holdings and cash. Cash already includes the fee."""
    kind: Literal["dividend", "split", "exit", "filled", "partial", "cancelled"]
    symbol: Symbol
    client_id: Token | Literal[""] = ""
    signed: int = 0
    price: Proceeds | None = None
    fee: Nonnegative = 0
    cash: int = 0
    reason: str = Field(default="", max_length=64)

    @model_validator(mode="after")
    def economics(self):
        identifier(self.symbol)
        order = self.kind in ("filled", "partial", "cancelled")
        if bool(self.client_id) != order or bool(self.reason) != (self.kind == "cancelled"):
            raise ValueError("Expected order identity only for orders and reason only for cancellations")
        if self.kind in ("filled", "partial"):
            valid = (self.signed and self.price and self.fee == commission(self.signed)
                     and self.cash == -self.signed*self.price-self.fee)
        elif self.kind == "exit":
            valid = (not self.fee and self.signed <= 0
                     and (self.signed == self.cash == 0 if self.price is None else self.cash == -self.signed*self.price))
        elif self.kind == "dividend":
            valid = self.price and not self.signed and not self.fee and self.cash > 0 and self.cash % self.price == 0
        else:
            valid = (not self.fee and not self.cash and self.price is None
                     and bool(self.signed) == (self.kind == "split"))
        if not valid:
            raise ValueError("Inconsistent settlement deltas")
        return self


def _actions(tick, holdings, exits):
    """Generate the opening entitlements from prior shares, before any execution."""
    notices = []
    for action in tick.actions:
        symbol = action.symbol
        before = holdings.get(symbol, 0)
        if not before:
            continue
        after, fraction = divmod(before*action.numerator, action.denominator)
        if fraction:
            raise Conflict(f"{symbol}: fractional shares after split")
        if action.dividend:
            notices.append(Notice(kind="dividend", symbol=symbol, price=action.dividend,
                                  cash=before*action.dividend))
        if after != before:
            notices.append(Notice(kind="split", symbol=symbol, signed=after-before))
    for symbol, payout in tick.exits:
        if symbol in exits:
            if exits[symbol] == payout:
                continue
            if exits[symbol] is not None:
                raise Conflict("Revision of confirmed delisting proceeds")
        # Unknown proceeds retain the original shares without a price.
        signed = 0 if payout is None else -holdings.get(symbol, 0)
        notices.append(Notice(kind="exit", symbol=symbol, price=payout, signed=signed,
                              cash=0 if payout is None else -signed*payout))
    return notices


def _restriction(order, tick, prices, exits, splits, unpriced):
    symbol = order.symbol
    if symbol in exits:
        return "delisted"
    if symbol in splits:
        return "split"
    if symbol in tick.suspended:
        return "suspended"
    if symbol not in prices:
        return "missing_price"
    if order.signed > 0 and tick.members is not None and symbol not in tick.members:
        return "not_member"
    if unpriced and order.signed > 0:
        return "unpriced_holdings"
    return ""


def _match(order, reason, price, capacity, shares, cash):
    key = dict(client_id=order.client_id, symbol=order.symbol)

    def cancel(why):
        return Notice(kind="cancelled", reason=why, **key)

    if reason:
        return (cancel(reason),)
    amount = min(abs(order.signed), capacity)
    if not amount:
        return (cancel("capacity"),)
    signed = amount if order.signed > 0 else -amount
    fee = commission(signed)
    cost = signed*price+fee
    if shares+signed < 0:
        return (cancel("shares_limit"),)
    if cash < cost:
        return (cancel("cash_limit"),)
    complete = signed == order.signed
    fill = Notice(kind="filled" if complete else "partial", signed=signed, price=price,
                  fee=fee, cash=-cost, **key)
    return (fill,) if complete else (fill, cancel("capacity"))


def exposure_breach(values, nav):
    return 100*sum(values) > 48*nav or 100*max(values, default=0) > 42*nav


def _opening_limit(fill, cap, holdings, prices, cash):
    if abs(fill.signed)*fill.price > cap:
        return "notional_limit"
    if fill.signed > 0:
        exposure = {s: q*prices[s] for s, q in holdings.items() if q}
        nav = cash+sum(exposure.values())-fill.fee
        exposure[fill.symbol] = exposure.get(fill.symbol, 0)+fill.signed*fill.price
        if exposure_breach(exposure.values(), nav):
            return "exposure_limit"
    return ""


def settle(balance: Balance, tick: Tick, working: tuple[Ticket, ...] = (), *,
           max_order_atoms: int | None = None) -> tuple[Balance, tuple[Notice, ...]]:
    """Apply one tick. The caller owns sequencing, duplicate detection and expiry."""
    balance = Balance.model_validate(balance)
    tick = Tick.model_validate(tick)
    if max_order_atoms is not None and (type(max_order_atoms) is not int or max_order_atoms <= 0):
        raise ValueError("Expected a positive notional cap")
    if not isinstance(working, tuple):
        raise ValueError("Expected a tuple of working orders")
    working = tuple(Ticket.model_validate(o) for o in working)
    if len({o.client_id for o in working}) != len(working):
        raise Conflict("Duplicate working order")
    prices, exits = dict(tick.prices), dict(balance.exits)
    if exits.keys() & (prices.keys() | {a.symbol for a in tick.actions}):
        raise Conflict("Quote or action after delisting")
    if tick.kind == "close":
        return balance.model_copy(update=dict(marks=tick.prices)), ()

    holdings = dict(balance.positions)
    cash, fees = balance.cash, balance.fees
    notices = _actions(tick, holdings, exits)
    for event in notices:
        cash += event.cash
        if event.signed:
            holdings[event.symbol] += event.signed
        if event.kind == "exit":
            exits[event.symbol] = event.price

    splits = {a.symbol for a in tick.actions if a.numerator != a.denominator}
    unpriced = any(q and s not in prices for s, q in holdings.items())
    remaining = dict(tick.capacity)
    for order in working:
        symbol = order.symbol
        reason = _restriction(order, tick, prices, exits, splits, unpriced)
        events = _match(order, reason, prices.get(symbol), remaining.get(symbol, abs(order.signed)),
                        holdings.get(symbol, 0), cash)
        fill = events[0]
        if fill.signed and max_order_atoms is not None:
            reason = _opening_limit(fill, max_order_atoms, holdings, prices, cash)
            if reason:
                notices.append(Notice(kind="cancelled", client_id=order.client_id, symbol=symbol, reason=reason))
                continue
        notices.extend(events)
        if fill.signed:
            cash += fill.cash
            fees += fill.fee
            holdings[symbol] = holdings.get(symbol, 0)+fill.signed
            if symbol in remaining:
                remaining[symbol] -= abs(fill.signed)

    updated = Balance(cash=cash, positions=tuple(sorted((s, q) for s, q in holdings.items() if q)),
                      fees=fees, marks=tick.prices, exits=tuple(sorted(exits.items())))
    return updated, tuple(notices)
