"""Non-atomic two-leg instructions and signed exposure attributable to their fills."""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from ..event import OrderEvent
from .common import validate_order


@dataclass(frozen=True)
class OrderGroup:
    """A concurrent pair, or a parent followed by a child after full execution."""

    group_id: str
    first: OrderEvent
    second: OrderEvent
    mode: str = "pair"

    def __post_init__(self):
        if not isinstance(self.group_id, str) or not self.group_id.strip() or self.mode not in ("pair", "linked"):
            raise ValueError("Expected group ID and pair or linked mode")
        for leg in (self.first, self.second):
            validate_order(leg)
        if self.first.order_id == self.second.order_id or self.first.datetime != self.second.datetime:
            raise ValueError("Legs require distinct IDs and one decision close")
        if self.mode == "pair" and self.first.symbol == self.second.symbol:
            raise ValueError("Concurrent legs require distinct symbols")


@dataclass(frozen=True)
class Exposure:
    group_id: str
    mode: str
    order_ids: tuple[str, str]
    status: str
    leg_status: tuple[str, str]
    targets: tuple[int, int]
    signed: tuple[int, int]
    marked: tuple[Decimal, Decimal]
    unmatched: tuple[Fraction, Fraction]
    gross: Decimal
    net: Decimal
    residual_gross: Fraction


def exposure(group, first, second, marks):
    legs = (first, second)
    statuses = (first.status, second.status)
    if any(status in {"CANCELLED", "REJECTED"} for status in statuses):
        status = "FAILED"
    elif statuses == ("FILLED", "FILLED"):
        status = "COMPLETE"
    else:
        status = "LIVE"
    targets = tuple(s.order.quantity for s in legs)
    signed = tuple(s.filled if s.order.direction == "BUY" else -s.filled for s in legs)
    prices = tuple(marks[s.order.symbol] for s in legs)
    marked = tuple(q * p for q, p in zip(signed, prices))
    fraction = min(Fraction(s.filled, s.order.quantity) for s in legs)
    unmatched = tuple((s.filled - fraction * s.order.quantity) * (1 if s.order.direction == "BUY" else -1)
                      for s in legs)
    residual = sum(abs(q) * Fraction(p) for q, p in zip(unmatched, prices))
    return Exposure(group.group_id, group.mode, (first.order.order_id, second.order.order_id),
                    status, statuses, targets, signed, marked, unmatched,
                    sum(map(abs, marked)), sum(marked), residual)
