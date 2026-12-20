"""Receive-ordered reference books for a single normalized instrument stream."""
from dataclasses import KW_ONLY, dataclass, replace
from typing import Iterable, Iterator

from ..ticks import SequenceTracker, Status, Tick


def _positive(n):
    return type(n) is int and 0 < n < 2**63


@dataclass(frozen=True, slots=True)
class Entry:
    side: str
    price: int
    qty: int
    order_id: int | None = None

    def __post_init__(self):
        if (self.side not in ("bid", "ask") or not _positive(self.price) or not _positive(self.qty)
                or self.order_id is not None and not _positive(self.order_id)):
            raise ValueError("Expected bid/ask, positive ticks, lots and optional order ID")


@dataclass(frozen=True, slots=True)
class Message:
    """One atomic book operation. Snapshots and checks list orders in queue order."""
    seq: int
    exchange_ns: int
    receive_ns: int
    kind: str
    _: KW_ONLY
    side: str | None = None
    price: int | None = None
    qty: int | None = None
    order_id: int | None = None
    entries: tuple[Entry, ...] = ()
    venue: int = 0
    channel: int = 0
    instrument: str = "DEMO"

    @property
    def tick(self):
        return Tick(self.venue, self.channel, self.seq, self.exchange_ns, self.receive_ns,
                    self.kind == "snapshot")

    def __post_init__(self):
        self.tick  # Validate the same envelope as the batch replay.
        if not isinstance(self.instrument, str) or not self.instrument.strip():
            raise ValueError("Expected instrument ID")
        if not isinstance(self.entries, tuple) or any(not isinstance(e, Entry) for e in self.entries):
            raise ValueError("Expected immutable book entries")
        if self.kind in ("snapshot", "check", "quote"):
            valid = self.side is self.price is self.qty is self.order_id is None
        elif self.entries:
            valid = False
        elif self.kind in ("cancel", "execute"):
            valid = self.side is self.price is None and _positive(self.qty) and _positive(self.order_id)
        elif self.kind == "trade":
            valid = (self.side in (None, "bid", "ask") and _positive(self.price)
                     and _positive(self.qty) and self.order_id is None)
        elif self.kind == "level":
            valid = (self.side in ("bid", "ask") and _positive(self.price) and type(self.qty) is int
                     and 0 <= self.qty < 2**63 and self.order_id is None)
        elif self.kind == "add":
            valid = (self.side in ("bid", "ask") and _positive(self.price)
                     and _positive(self.qty) and _positive(self.order_id))
        else:
            valid = False
        if not valid:
            raise ValueError("Invalid book operation or fields")


@dataclass(frozen=True, slots=True)
class Trade:
    price: int
    qty: int
    side: str | None  # aggressor: bid buys, ask sells


@dataclass(frozen=True, slots=True)
class View:
    """Local state immediately after receipt. Stale messages never repeat prints."""
    message: Message
    status: Status
    valid: bool
    bids: tuple[tuple[int, int], ...]
    asks: tuple[tuple[int, int], ...]
    orders: tuple[Entry, ...]
    trade: Trade | None


def _priority(entry):
    return (0, -entry.price) if entry.side == "bid" else (1, entry.price)


def _image(entries, depth):
    # Stable sort preserves input priority within a queue.
    ordered = tuple(sorted(entries, key=_priority))
    bids, asks, ids = {}, {}, set()
    for row in ordered:
        levels = bids if row.side == "bid" else asks
        if depth == "L3":
            if row.order_id is None or row.order_id in ids:
                raise ValueError("Missing or duplicate active order ID")
            ids.add(row.order_id)
        elif row.order_id is not None or row.price in levels or depth == "L1" and levels:
            raise ValueError("Invalid quote depth or duplicate price level")
        levels[row.price] = levels.get(row.price, 0) + row.qty
    if bids and asks and next(iter(bids)) >= next(iter(asks)):
        raise ValueError("Locked or crossed book")
    return ordered, tuple(bids.items()), tuple(asks.items())


class Book:
    """One sequence domain with one instrument. Use separate books across streams."""

    def __init__(self, depth, *, venue=0, channel=0, instrument="DEMO"):
        if depth not in ("L1", "L2", "L3"):
            raise ValueError("Expected L1, L2 or L3")
        Tick(venue, channel, 0, 0, 0)
        if not isinstance(instrument, str) or not instrument.strip():
            raise ValueError("Expected instrument ID")
        self.depth = depth
        self._key = venue, channel, instrument
        self._tracker = SequenceTracker()
        self._invalidate()

    def _invalidate(self):
        self._entries = self._bids = self._asks = ()
        self._valid = False

    def _change(self, m):
        if m.kind == "check":
            if _image(m.entries, self.depth)[0] != self._entries:
                raise ValueError("Book snapshot mismatch")
            return self._entries, None
        if m.kind == "trade":
            return self._entries, Trade(m.price, m.qty, m.side)
        if self.depth == "L1" and m.kind == "quote":
            return m.entries, None
        if self.depth == "L2" and m.kind == "level":
            rest = tuple(e for e in self._entries if (e.side, e.price) != (m.side, m.price))
            if m.qty:
                return (*rest, Entry(m.side, m.price, m.qty)), None
            if len(rest) == len(self._entries):
                raise ValueError("Deleting absent level")
            return rest, None
        if self.depth == "L3":
            if m.kind == "add":
                return (*self._entries, Entry(m.side, m.price, m.qty, m.order_id)), None
            if m.kind in ("cancel", "execute"):
                order = next((e for e in self._entries if e.order_id == m.order_id), None)
                if order is None or order.qty < m.qty:
                    raise ValueError("Missing order or excessive reduction")
                trade = None
                if m.kind == "execute":
                    if next(e for e in self._entries if e.side == order.side) != order:
                        raise ValueError("Execution violates price-time priority")
                    trade = Trade(order.price, m.qty, "ask" if order.side == "bid" else "bid")
                rows = tuple(replace(e, qty=e.qty-m.qty) if e is order else e
                             for e in self._entries if e is not order or e.qty > m.qty)
                return rows, trade
        raise ValueError("Operation incompatible with book depth")

    def apply(self, message: Message) -> View:
        if (message.venue, message.channel, message.instrument) != self._key:
            raise ValueError("Wrong venue, channel or instrument")
        status = self._tracker.update(message.tick)
        trade = None
        if status in (Status.WAIT, Status.GAP):
            self._invalidate()
        elif status == Status.APPLY and not self._valid:
            # A rejected state transition consumed a sequence. Require a fresh full image.
            status = Status.WAIT
        elif status in (Status.APPLY, Status.SNAPSHOT):
            try:
                if status == Status.SNAPSHOT:
                    rows = message.entries
                else:
                    rows, trade = self._change(message)
                if not self._valid or rows is not self._entries:
                    self._entries, self._bids, self._asks = _image(rows, self.depth)
                self._valid = True
            except ValueError:
                self._invalidate()
                raise
        return View(message, status, self._valid, self._bids, self._asks,
                    self._entries if self.depth == "L3" else (), trade)


def replay(messages: Iterable[Message], depth, *, as_of=None, venue=0, channel=0,
           instrument="DEMO") -> Iterator[View]:
    """Consume an ordered stream through an inclusive local receive-time cutoff."""
    if as_of is not None and (type(as_of) is not int or not 0 <= as_of < 2**63):
        raise ValueError("Expected a nanosecond cutoff")
    book = Book(depth, venue=venue, channel=channel, instrument=instrument)
    for message in messages:
        if as_of is not None and message.receive_ns > as_of:
            break
        yield book.apply(message)
