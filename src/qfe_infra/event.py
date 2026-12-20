"""Immutable bar replay messages and account notifications."""

from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from typing import ClassVar

import pandas as pd

from .config import utc_timestamp


class Event:
    type: ClassVar[str]


@dataclass(frozen=True)
class MarketEvent(Event):
    datetime: pd.Timestamp
    type: ClassVar[str] = "MARKET"

    def __post_init__(self):
        object.__setattr__(self, "datetime", utc_timestamp(self.datetime))


@dataclass(frozen=True)
class SignalEvent(Event):
    strategy_id: str
    symbol: str
    datetime: pd.Timestamp
    signal_type: str
    strength: float = 1.0
    type: ClassVar[str] = "SIGNAL"

    def __post_init__(self):
        object.__setattr__(self, "datetime", utc_timestamp(self.datetime))
        if self.signal_type not in {"LONG", "SHORT", "EXIT"}:
            raise ValueError("unknown signal_type")
        if not isfinite(self.strength) or self.strength <= 0:
            raise ValueError("strength must be finite and positive")


@dataclass(frozen=True)
class TargetWeightsEvent(Event):
    """One immutable batch of close-time SIGNAL instructions."""

    strategy_id: str
    datetime: pd.Timestamp
    targets: tuple[tuple[str, float], ...]
    type: ClassVar[str] = "SIGNAL"

    def __post_init__(self):
        object.__setattr__(self, "datetime", utc_timestamp(self.datetime))
        weights = dict(self.targets)
        if len(weights) != len(self.targets):
            raise ValueError("Duplicate target symbol")
        object.__setattr__(self, "targets", tuple(weights.items()))


@dataclass(frozen=True)
class OrderEvent(Event):
    order_id: str
    strategy_id: str
    symbol: str
    datetime: pd.Timestamp
    order_type: str
    quantity: int
    direction: str
    type: ClassVar[str] = "ORDER"

    def __post_init__(self):
        object.__setattr__(self, "datetime", utc_timestamp(self.datetime))
        if not self.order_id:
            raise ValueError("order_id is required")
        if self.order_type != "MKT":
            raise ValueError("v1 supports MKT orders only")
        if type(self.quantity) is not int or self.quantity <= 0:
            raise ValueError("quantity must be a positive integer")
        if self.direction not in {"BUY", "SELL"}:
            raise ValueError("direction must be BUY or SELL")


@dataclass(frozen=True)
class FillEvent(Event):
    fill_id: str
    order_id: str
    strategy_id: str
    timeindex: pd.Timestamp
    symbol: str
    exchange: str
    quantity: int
    direction: str
    fill_price: float
    commission: float
    type: ClassVar[str] = "FILL"

    def __post_init__(self):
        object.__setattr__(self, "timeindex", utc_timestamp(self.timeindex))
        if not self.fill_id or not self.order_id:
            raise ValueError("fill_id and order_id are required")
        if type(self.quantity) is not int or self.quantity <= 0:
            raise ValueError("quantity must be a positive integer")
        if self.direction not in {"BUY", "SELL"}:
            raise ValueError("invalid fill direction")
        if not isfinite(self.fill_price) or self.fill_price <= 0:
            raise ValueError("fill_price must be finite and positive")
        if not isfinite(self.commission) or self.commission < 0:
            raise ValueError("commission must be finite and nonnegative")


@dataclass(frozen=True)
class OrderUpdate:
    order: OrderEvent
    status: str
    datetime: pd.Timestamp
    reason: str = ""

    def __post_init__(self):
        if self.status not in {"SUBMITTED", "FILLED", "REJECTED", "CANCELLED"}:
            raise ValueError("invalid order status")
        object.__setattr__(self, "datetime", utc_timestamp(self.datetime))



@dataclass(frozen=True)
class CorporateActionUpdate:
    """Pre-open account notification, separate from order and fill events."""

    datetime: pd.Timestamp
    symbol: str
    shares_before: int
    shares_after: int
    div_cash: Decimal
    split_factor: Decimal
    cash_credit: float


@dataclass(frozen=True)
class ShareChangeEvent(Event):
    """One signed, nonzero whole-share request at a published close."""

    strategy_id: str
    symbol: str
    datetime: pd.Timestamp
    shares: int
    type: ClassVar[str] = "SIGNAL"
    signal_type: ClassVar[str] = "SHARES"

    def __post_init__(self):
        object.__setattr__(self, "datetime", utc_timestamp(self.datetime))
        if type(self.shares) is not int or not self.shares:
            raise ValueError("shares must be a nonzero signed integer")
