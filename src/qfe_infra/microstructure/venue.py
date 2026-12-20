"""Small single-instrument price/time venue with separate exchange and trader clocks."""
from dataclasses import asdict, dataclass, replace
from heapq import heappop, heappush
from itertools import count
from typing import Callable

import pandas as pd

from .book import Book, Entry, Message, View


def _ns(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError("Expected nonnegative int64 nanoseconds")
    return value


@dataclass(frozen=True)
class Latency:
    outbound: int
    feed: int
    response: int

    def __post_init__(self):
        for delay in (self.outbound, self.feed, self.response):
            _ns(delay)


@dataclass(frozen=True)
class Limit:
    order_id: int
    side: str
    price: int
    qty: int
    ioc: bool = False

    def __post_init__(self):
        Entry(self.side, self.price, self.qty, self.order_id)
        if self.order_id is None or type(self.ioc) is not bool:
            raise ValueError("Expected order ID and boolean IOC")


@dataclass(frozen=True)
class Cancel:
    order_id: int

    def __post_init__(self):
        if type(self.order_id) is not int or not 0 < self.order_id < 2**63:
            raise ValueError("Invalid order ID")


@dataclass(frozen=True)
class Send:
    send_ns: int
    trader: str
    action: Limit | Cancel


@dataclass(frozen=True)
class Fill:
    match: int
    exchange_ns: int
    maker: int
    taker: int
    buyer: str
    seller: str
    price: int
    qty: int


@dataclass(frozen=True)
class Response:
    trader: str
    order_id: int
    exchange_ns: int
    receive_ns: int
    kind: str
    remaining: int
    match: int = 0
    lots: int = 0
    price: int = 0
    fee: int = 0


@dataclass(frozen=True)
class Local:
    """Only public messages and private reports already delivered to this trader."""
    now: int
    trader: str
    book: View | None
    reports: tuple[Response, ...]
    position: int
    cash: int


@dataclass(frozen=True)
class Timer:
    at_ns: int
    trader: str
    decide: Callable[[Local], tuple[Limit | Cancel, ...]]


@dataclass
class Session:
    requests: list[dict]
    tape: list[Message]
    fills: list[Fill]
    responses: list[Response]
    observations: list[Local]
    accounts: dict[str, dict]
    closing: View

    def tables(self):
        decisions = [dict(ns=v.now, trader=v.trader, reports=len(v.reports), cash=v.cash, position=v.position,
                          seq=v.book.message.seq if v.book else None,
                          bid=v.book.bids[0][0] if v.book and v.book.bids else None,
                          ask=v.book.asks[0][0] if v.book and v.book.asks else None)
                     for v in self.observations]
        result = dict(orders=self.requests, tape=[asdict(m) for m in self.tape],
                      fills=[asdict(f) for f in self.fills], responses=[asdict(r) for r in self.responses],
                      decisions=decisions, accounts=[dict(trader=k, **v) for k, v in self.accounts.items()])
        return {k: pd.DataFrame(rows, dtype=object).rename_axis("row") for k, rows in result.items()}


class _Venue:
    """Exchange messages feed an authoritative L3 book and one delayed copy per participant."""
    SEND, ARRIVAL, FEED, REPLY, DECISION = range(5)

    def __init__(self, latency, fee):
        self.latency = dict(latency)
        if not self.latency or any(not isinstance(k, str) or not k or not isinstance(v, Latency)
                                   for k, v in self.latency.items()):
            raise ValueError("Expected named participants with latencies")
        if type(fee) is not int or fee < 0:
            raise ValueError("Expected nonnegative integer fee per lot")
        self.fee = fee
        self.queue, self.serial = [], count()
        self.public = Book("L3")
        self.copies = {k: Book("L3") for k in self.latency}
        self.views = dict.fromkeys(self.latency)
        self.reports = {k: [] for k in self.latency}
        self.cash = dict.fromkeys(self.latency, 0)
        self.position = dict.fromkeys(self.latency, 0)
        self.owner = {}
        self.now = 0
        self.requests, self.tape, self.fills, self.responses, self.observations = [], [], [], [], []
        self.publish("snapshot")

    def schedule(self, at, phase, key, value):
        heappush(self.queue, (_ns(at), phase, next(self.serial), key, value))

    def send(self, order):
        if (not isinstance(order, Send) or order.trader not in self.latency
                or not isinstance(order.action, (Limit, Cancel))):
            raise ValueError("Invalid trader or instruction")
        arrival = _ns(order.send_ns) + self.latency[order.trader].outbound
        self.schedule(arrival, self.ARRIVAL, order.trader, order)

    def publish(self, kind, **fields):
        message = Message(len(self.tape), self.now, self.now, kind, **fields)
        self.exchange = self.public.apply(message)
        self.tape.append(message)
        for key, delay in self.latency.items():
            local = replace(message, receive_ns=self.now+delay.feed)
            self.schedule(local.receive_ns, self.FEED, key, local)

    def respond(self, key, oid, kind, remaining=0, **fields):
        receive = self.now+self.latency[key].response
        reply = Response(key, oid, self.now, receive, kind, remaining, **fields)
        self.schedule(receive, self.REPLY, key, reply)

    def arrive(self, key, request):
        order = request.action
        oid = order.order_id
        self.requests.append(dict(send_ns=request.send_ns, arrival_ns=self.now, trader=key,
                                  kind=type(order).__name__, **asdict(order)))
        if isinstance(order, Cancel):
            live = next((e for e in self.exchange.orders if e.order_id == oid), None)
            if live is None or self.owner[oid] != key:
                self.respond(key, oid, "cancel_rejected")
            else:
                self.publish("cancel", order_id=oid, qty=live.qty)
                self.respond(key, oid, "cancelled")
            return
        if oid in self.owner:
            self.respond(key, oid, "duplicate_id")
            return
        self.owner[oid] = key
        remaining = order.qty
        self.respond(key, oid, "accepted", remaining)
        sign = 1 if order.side == "bid" else -1
        while remaining:
            head = next((e for e in self.exchange.orders if e.side != order.side), None)
            if head is None or sign*(order.price-head.price) < 0:
                break
            passive = self.owner[head.order_id]
            if passive == key:
                self.respond(key, oid, "self_trade_prevented")
                return
            size = min(remaining, head.qty)
            remaining -= size
            buyer, seller = (key, passive) if sign > 0 else (passive, key)
            trade = Fill(len(self.fills)+1, self.now, head.order_id, oid, buyer, seller, head.price, size)
            self.fills.append(trade)
            self.publish("execute", order_id=head.order_id, qty=size)
            for who, ident, signed, rest in [(passive, head.order_id, -sign*size, head.qty-size),
                                             (key, oid, sign*size, remaining)]:
                self.respond(who, ident, "fill", rest, match=trade.match, lots=signed,
                             price=head.price, fee=size*self.fee)
        if remaining:
            if order.ioc:
                self.respond(key, oid, "expired")
            else:
                self.publish("add", order_id=oid, side=order.side, price=order.price, qty=remaining)
                self.respond(key, oid, "resting", remaining)

    def run(self, orders, timers):
        # Queue sends, not future arrivals. Earlier decisions retain tie priority.
        for order in orders:
            if not isinstance(order, Send):
                raise ValueError("Expected Send")
            self.schedule(order.send_ns, self.SEND, order.trader, order)
        batches = {}
        for timer in timers:
            if not isinstance(timer, Timer) or timer.trader not in self.latency or not callable(timer.decide):
                raise ValueError("Invalid decision timer")
            batches.setdefault(_ns(timer.at_ns), []).append(timer)
        for at, group in batches.items():
            self.schedule(at, self.DECISION, None, group)
        while self.queue:
            self.now, phase, _, key, event = heappop(self.queue)
            if phase == self.SEND:
                self.send(event)
            elif phase == self.ARRIVAL:
                self.arrive(key, event)
            elif phase == self.FEED:
                self.views[key] = self.copies[key].apply(event)
            elif phase == self.REPLY:
                self.responses.append(event)
                self.reports[key].append(event)
                self.cash[key] -= event.lots*event.price+event.fee
                self.position[key] += event.lots
            else:
                # One batch prevents zero-latency actions from leaking to same-time decisions.
                for timer in event:
                    who = timer.trader
                    local = Local(self.now, who, self.views[who], tuple(self.reports[who]),
                                  self.position[who], self.cash[who])
                    self.observations.append(local)
                    for action in timer.decide(local):
                        self.send(Send(self.now, who, action))

    def result(self, mark):
        # Independent clearing from exchange matches, after all responses have arrived.
        accounts = {}
        for who, view in self.views.items():
            bought = [f for f in self.fills if f.buyer == who]
            sold = [f for f in self.fills if f.seller == who]
            qty = sum(f.qty for f in bought)-sum(f.qty for f in sold)
            fees = self.fee*sum(f.qty for f in bought+sold)
            cash = sum(f.price*f.qty for f in sold)-sum(f.price*f.qty for f in bought)-fees
            if (qty != self.position[who] or cash != self.cash[who] or view.orders != self.exchange.orders
                    or view.message.seq != self.exchange.message.seq):
                raise ArithmeticError("Exchange and local records disagree")
            accounts[who] = dict(cash=cash, position=qty, fees=fees, equity=cash+qty*mark)
        if sum(row["equity"]+row["fees"] for row in accounts.values()) != 0:
            raise ArithmeticError("Clearing discrepancy")
        return Session(self.requests, self.tape, self.fills, self.responses, self.observations,
                       accounts, self.exchange)


def simulate(latency, orders, *, timers=(), fee=0, mark):
    """One synthetic session, zero opening balances. Mark in integer ticks at the end only."""
    if type(mark) is not int or mark <= 0:
        raise ValueError("Expected positive integer mark")
    venue = _Venue(latency, fee)
    venue.run(orders, timers)
    return venue.result(mark)
