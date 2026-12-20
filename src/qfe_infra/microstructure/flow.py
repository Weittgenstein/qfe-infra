"""Causal order-flow observations on the receive clock."""
from collections import deque
from dataclasses import dataclass
from math import fsum, log, log1p, sqrt
from typing import Iterable, Iterator

from ..ticks import Status
from .book import Message, View, replay


@dataclass(frozen=True, slots=True)
class Observation:
    view: View
    mid_ticks: float | None = None
    imbalance: float | None = None
    ofi: int | None = None
    sign: int | None = None
    method: str | None = None
    confidence: str | None = None
    signed_lots: int | None = None
    unknown_lots: int | None = None
    realized_volatility: float | None = None


def _direction(trade, twice_mid, tick):
    if trade.side is not None:
        return (1 if trade.side == "bid" else -1), "reported", "high"
    if twice_mid is not None and 2*trade.price != twice_mid:
        return (1 if 2*trade.price > twice_mid else -1), "midpoint", "medium"
    return (tick, "tick", "low") if tick else (0, "unknown", "none")


def _flow(previous, current, side):
    p0, q0 = previous
    p1, q1 = current
    move = side*(p1-p0)
    return side*(q1*(move >= 0)-q0*(move <= 0))


def features(messages: Iterable[Message], depth, *, window_ns=1_000_000_000, as_of=None,
             venue=0, channel=0, instrument="DEMO") -> Iterator[Observation]:
    """Emit one observation per received message. Only complete, fresh updates carry signals."""
    if type(window_ns) is not int or window_ns <= 0:
        raise ValueError("Expected a positive lookback in nanoseconds")
    prints, changes = deque(), deque()
    previous = last_price = None
    tick = signed = unknown = 0
    variance = 0.
    for view in replay(messages, depth, as_of=as_of, venue=venue, channel=channel, instrument=instrument):
        if not view.valid or view.status == Status.SNAPSHOT:
            prints.clear()
            changes.clear()
            previous = last_price = None
            tick = signed = unknown = 0
            variance = 0.
        if not view.valid or view.status == Status.STALE or view.message.kind == "check":
            yield Observation(view)
            continue

        now = view.message.receive_ns
        start = now-window_ns
        sign = method = confidence = None
        trade = view.trade
        if trade:
            if last_price is not None and last_price != trade.price:
                tick = 1 if trade.price > last_price else -1
            prior_mid = previous[3] if previous else None
            sign, method, confidence = _direction(trade, prior_mid, tick)
            delta = sign*trade.qty
            ambiguous = trade.qty if not sign else 0
            prints.append((now, delta, ambiguous))
            signed += delta
            unknown += ambiguous
            last_price = trade.price
        while prints and prints[0][0] <= start:
            _, delta, ambiguous = prints.popleft()
            signed -= delta
            unknown -= ambiguous

        mid = imbalance = ofi = vol = None
        if view.bids and view.asks:
            bid, ask = view.bids[0], view.asks[0]
            twice_mid = bid[0]+ask[0]
            mid = twice_mid/2
            imbalance = (bid[1]-ask[1])/(bid[1]+ask[1])
            if previous:
                stamp, old_bid, old_ask, old_mid = previous
                ofi = _flow(old_bid, bid, 1)+_flow(old_ask, ask, -1)
                # Keep both endpoints inside (start, now]. Store only nonzero changes.
                while changes and changes[0][0] <= start:
                    _, expired = changes.popleft()
                    variance -= expired
                    if not changes or variance < 1e-8*expired:  # Recover small residuals.
                        variance = fsum(change for _, change in changes)
                if stamp > start:
                    if twice_mid != old_mid:
                        relative = (twice_mid-old_mid)/old_mid
                        value = log1p(relative) if abs(relative) < .5 else log(twice_mid/old_mid)
                        changes.append((stamp, value**2))
                        variance += value**2
                    vol = sqrt(variance)
            previous = now, bid, ask, twice_mid
        else:
            previous = None
            changes.clear()
            variance = 0.
        yield Observation(view, mid, imbalance, ofi, sign, method, confidence,
                          signed, unknown, vol)
