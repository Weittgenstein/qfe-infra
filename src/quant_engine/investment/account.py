"""Long-only simulated custody in integer USD cents, with one live IOC child at a time."""
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from ..datasets.models import identifier, instant


def integer(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError(f"Expected integer >= {minimum}")
    return n


@dataclass(frozen=True)
class Put:
    """Cash-settled European index put. Premium and strike are per unit, in cents."""
    symbol: str
    index: str
    strike: int
    expiry: str
    multiplier: int = 100

    def __post_init__(self):
        if identifier(self.symbol) == identifier(self.index):
            raise ValueError("Duplicate put and index")
        integer(self.strike, 1)
        integer(self.multiplier, 1)
        object.__setattr__(self, "expiry", instant(self.expiry).isoformat())


_PASSIVE = {"HOLD", "ABSTAIN", "BLOCKED"}


@dataclass(frozen=True)
class Intent:
    """Absolute lots. Unspecified positions are retained, including any existing hedge."""
    action: str
    targets: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self):
        if self.action not in _PASSIVE | {"REBALANCE", "REDUCE", "EXIT"}:
            raise ValueError("Unknown investment intent")
        if bool(self.targets) == (self.action in _PASSIVE):
            raise ValueError("Trading requires explicit targets, passive intents take none")
        targets = {identifier(k): integer(v) for k, v in self.targets.items()}
        if self.action == "EXIT" and any(targets.values()):
            raise ValueError("Exit targets must be zero")
        object.__setattr__(self, "targets", MappingProxyType(targets))


@dataclass(frozen=True)
class Mandate:
    """Pretrade limits on target market value at decision marks, in cents."""
    assets: frozenset[str] | None = None
    reserve: int = 0
    max_name: int | None = None
    max_premium: int | None = None
    enabled: bool = True

    def __post_init__(self):
        integer(self.reserve)
        if type(self.enabled) is not bool:
            raise ValueError("Invalid permission")
        for n in (self.max_name, self.max_premium):
            if n is not None:
                integer(n)
        if self.assets is not None:
            if isinstance(self.assets, str):
                raise ValueError("Expected an asset collection")
            object.__setattr__(self, "assets", frozenset(map(identifier, self.assets)))


class Account:
    """Simulated cash account. Orders reserve before matching and settle on receipt."""

    def __init__(self, cash, *, puts=(), mandate=Mandate()):
        self.initial = integer(cash, 1)
        puts = tuple(puts)
        self.puts = MappingProxyType({put.symbol: put for put in puts})
        self.indices = frozenset(put.index for put in puts)
        if self.indices.intersection(self.puts) or len(self.puts) != len(puts):
            raise ValueError("Ambiguous contract")
        if not isinstance(mandate, Mandate) or cash < mandate.reserve:
            raise ValueError("Invalid mandate")
        self.mandate = mandate
        self.cash = cash
        self._positions = {}
        self.events = []
        self._matches = {}
        self._child = None
        self._remaining = {}
        self._fee = 0
        self._last = None
        self._decision = None
        self._premium_marks = {}

    @property
    def positions(self):
        return MappingProxyType(self._positions)

    @property
    def reserved(self):
        if not self._child:
            return 0
        _, symbol, quantity, limit, _ = self._child
        return max(0, quantity) * (limit*self.multiplier(symbol) + self._fee)

    @property
    def free(self):
        return self.cash - self.mandate.reserve - self.reserved

    def multiplier(self, symbol):
        return self.puts[symbol].multiplier if symbol in self.puts else 1

    def nav(self, prices):
        return self.cash + sum(integer(prices[k], int(k not in self.puts))*v*self.multiplier(k)
                               for k, v in self.positions.items())

    def _check(self, at, *, settling=False):
        stamp = instant(at)
        if self._last is not None and stamp < self._last:
            raise ValueError("Backdated account event")
        if not settling and any(stamp >= instant(self.puts[k].expiry) for k in self._positions
                                if k in self.puts):
            raise ValueError("Settle expired options first")
        return stamp

    def _record(self, kind, at, **fields):
        self._last = at
        self.events.append(dict(kind=kind, at=at.isoformat(), cash=self.cash,
                                positions=dict(self.positions), reserved=self.reserved, **fields))

    def _blocked(self, targets, prices):
        m = self.mandate
        if not m.enabled or (m.assets is not None and targets.keys() - m.assets):
            return True
        if all(q <= self.positions.get(k, 0) for k, q in targets.items()):
            return False  # Existing breaches should not block risk reduction.
        values = {k: prices[k] * v * self.multiplier(k) for k, v in targets.items()}
        if m.max_name is not None and any(v > m.max_name for v in values.values()):
            return True
        premia = sum(v for k, v in values.items() if k in self.puts)
        return ((m.max_premium is not None and premia > m.max_premium)
                or sum(values.values()) > self.nav(prices)-m.reserve)

    def approve(self, intent, at, prices, *, fee=1):
        """Review a signed change against actual holdings. Returns the approved deltas."""
        stamp = self._check(at)
        if self._decision is not None or not isinstance(intent, Intent):
            raise ValueError("Account busy or invalid intent")
        targets = dict(self.positions) | dict(intent.targets)
        marks = {k: integer(prices[k], int(k not in self.puts)) for k in targets}
        for k in intent.targets:
            if k in self.indices or (k in self.puts and stamp >= instant(self.puts[k].expiry)):
                raise ValueError("Untradable index or expired option")
        delta = {k: v-self.positions.get(k, 0) for k, v in targets.items()
                 if v != self.positions.get(k, 0)}
        if intent.action == "REDUCE" and any(v > 0 for v in delta.values()):
            raise ValueError("Reduction increases holdings")
        action = intent.action
        if delta and self._blocked(targets, marks):
            action, delta = "BLOCKED", {}
        self._fee = integer(fee)
        self._premium_marks = {}
        self._remaining = delta.copy()
        self._decision = stamp
        self._record("decision", stamp, action=action, requested=intent.action,
                     targets=targets, prices=marks, fee=fee, approved=delta.copy())
        return delta

    def mark_hedges(self, at, prices):
        """Refresh all held put marks once at the open, before the first child."""
        stamp = self._check(at)
        if self._decision is None or stamp <= self._decision or self.events[-1]["kind"] != "decision":
            raise ValueError("Expected opening marks before execution")
        self._premium_marks = {k: integer(prices[k]) for k in self.positions if k in self.puts}
        self._record("marks", stamp, prices=self._premium_marks.copy())

    def buy_capacity(self, symbol, limit):
        """Check remaining funding and mandate room using actual holdings at the limit."""
        unit = integer(limit, 1)*self.multiplier(symbol)
        count = self.free//(unit+self._fee)
        held = self.positions.get(symbol, 0)
        cap = self.mandate.max_name
        if cap is not None:
            count = min(count, cap//unit-held)
        premium = self.mandate.max_premium
        if premium is not None and symbol in self.puts:
            for k, qty in self.positions.items():
                if k in self.puts and k != symbol:
                    if k not in self._premium_marks:
                        raise ValueError("Missing opening hedge marks")
                    premium -= self._premium_marks[k]*qty*self.multiplier(k)
            count = min(count, premium//unit-held)
        return max(0, count)

    def submit(self, symbol, quantity, limit, at):
        stamp = self._check(at)
        remaining = self._remaining.get(symbol, 0)
        if (self._child or not remaining or type(quantity) is not int or quantity*remaining <= 0
                or abs(quantity) > abs(remaining) or stamp <= self._decision):
            raise ValueError("Order outside approval")
        if symbol in self.puts and stamp >= instant(self.puts[symbol].expiry):
            raise ValueError("Expired option")
        unit = integer(limit, 1)*self.multiplier(symbol)
        if quantity > 0 and quantity*(unit+self._fee) > self.free:
            raise ValueError("Insufficient free cash")
        if quantity > 0 and quantity > self.buy_capacity(symbol, limit):
            raise ValueError("Order exceeds current mandate capacity")
        if quantity < 0 and (unit < self._fee or -quantity > self.positions.get(symbol, 0)):
            raise ValueError("Invalid sale")
        order = len(self.events)+1
        self._child = order, symbol, quantity, limit, stamp
        self._record("submit", stamp, order=order, symbol=symbol, quantity=quantity, limit=limit)
        return order

    def receive(self, order, match, quantity, price, executed_at, at):
        """Reports are idempotent by match ID, including retries after cancellation."""
        integer(order, 1)
        integer(price, 1)
        if not isinstance(match, str) or not match or match.startswith("expiry/") or type(quantity) is not int:
            raise ValueError("Invalid exchange report")
        when = instant(executed_at)
        key = order, quantity, price, when
        if match in self._matches:
            if key != self._matches[match] or when > instant(at):
                raise ValueError("Conflicting exchange report")
            return False
        stamp = self._check(at)
        if not self._child or order != self._child[0]:
            raise ValueError("Unexpected order")
        _, symbol, left, limit, sent = self._child
        if (not sent <= when <= stamp or quantity*left <= 0 or abs(quantity) > abs(left)
                or (price-limit)*quantity > 0 or
                (symbol in self.puts and stamp >= instant(self.puts[symbol].expiry))):
            raise ValueError("Invalid time, quantity or execution price")
        fee = abs(quantity)*self._fee
        multiple = self.multiplier(symbol)
        self.cash -= quantity*price*multiple + fee
        self._positions[symbol] = self.positions.get(symbol, 0)+quantity
        if not self.positions[symbol]:
            del self._positions[symbol]
        if symbol in self.puts and quantity > 0:
            self._premium_marks[symbol] = max(price, self._premium_marks.get(symbol, 0))
        self._remaining[symbol] -= quantity
        self._child = None if quantity == left else (order, symbol, left-quantity, limit, sent)
        self._matches[match] = key
        self._record("fill", stamp, executed_at=when.isoformat(), order=order, symbol=symbol,
                     match=match, quantity=quantity, price=price, multiplier=multiple, fee=fee)
        return True

    def cancel(self, order, at):
        stamp = self._check(at)
        if not self._child or self._child[0] != integer(order, 1):
            raise ValueError("No matching child")
        _, symbol, quantity, _, _ = self._child
        self._child = None
        self._record("cancel", stamp, symbol=symbol, order=order, quantity=quantity)

    def end(self, at):
        stamp = self._check(at)
        if self._child or self._decision is None:
            raise ValueError("Unresolved child or no decision")
        self._decision = None
        self._record("end", stamp, remaining=self._remaining.copy())
        self._remaining.clear()

    def expire(self, at, fixings):
        """Settle exactly at expiry using the official index fixing, once per series."""
        stamp = self._check(at, settling=True)
        if self._decision is not None:
            raise ValueError("Complete execution before settlement")
        due = [self.puts[k] for k in self.positions if k in self.puts and stamp >= instant(self.puts[k].expiry)]
        if any(stamp != instant(p.expiry) for p in due):
            raise ValueError("Use the contractual fixing instant")
        spots = {p.symbol: integer(fixings[p.index], 1) for p in due}
        for p in due:
            quantity = self._positions.pop(p.symbol)
            spot = spots[p.symbol]
            price = max(p.strike-spot, 0)
            self.cash += price*p.multiplier*quantity
            self._record("expiry", stamp, symbol=p.symbol, quantity=-quantity, price=price,
                         multiplier=p.multiplier, fee=0, spot=spot, strike=p.strike,
                         executed_at=p.expiry, match=f"expiry/{p.symbol}")

    def distribute(self, symbol, at, *, dividend=0, split=1):
        """Cash per old share in cents, followed by a positive integer forward split."""
        stamp = self._check(at)
        if self._decision is not None or symbol in self.puts or symbol not in self.positions:
            raise ValueError("Expected a settled stock holding")
        quantity = self._positions[symbol]
        credit = quantity*integer(dividend)
        self._positions[symbol] *= integer(split, 1)
        self.cash += credit
        self._record("distribution", stamp, symbol=symbol, dividend=dividend, split=split, credit=credit)

    def cashflow(self, at, *, income=0, liability=0):
        """Host-posted external cash flows in cents, outside any live order batch."""
        stamp = self._check(at)
        net = integer(income)-integer(liability)
        if self._decision is not None or self.free + net < 0:
            raise ValueError("Insufficient free cash or unresolved execution")
        self.cash += net
        self._record("cashflow", stamp, income=income, liability=liability)
