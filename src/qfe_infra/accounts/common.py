"""Exact USD execution records shared by the opt-in accounts."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from ..datasets.models import identifier, price
from ..event import OrderEvent


CENT = Decimal("0.01")
ZERO = Decimal(0)


def dollars(value):
    amount = price(value, allow_zero=True)
    if amount.as_tuple().exponent < -2:
        raise ValueError("Expected whole cents")
    return amount


def validate_order(order):
    if not isinstance(order, OrderEvent) or not isinstance(order.order_id, str) or not order.order_id.strip():
        raise ValueError("Expected OrderEvent with a string ID")
    identifier(order.symbol)


@dataclass(frozen=True)
class Execution:
    """The pair (order_id, sequence) identifies a fill across order revisions."""

    day: date
    order: OrderEvent
    sequence: int
    quantity: int
    price: Decimal
    fee: Decimal

    @property
    def signed(self):
        return self.quantity if self.order.direction == "BUY" else -self.quantity


def check(condition, field):
    if not condition:
        raise ValueError(f"Ledger mismatch: {field}")
