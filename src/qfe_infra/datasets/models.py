"""Raw daily bars and shared validation of identifiers, dates, instants and prices."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
import re

import pandas as pd


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Z][A-Z0-9_.-]{0,31}", value):
        raise ValueError("Identifiers must be uppercase ASCII letters/digits with . _ or -")
    if value.endswith(".") or value.split(".")[0] in {
        "CON", "PRN", "AUX", "NUL",
        *("COM" + str(i) for i in range(1, 10)),
        *("LPT" + str(i) for i in range(1, 10)),
    }:
        raise ValueError("Identifier is not a portable file name")
    return value


def session_date(value):
    if type(value) is not date:
        raise ValueError("Use a datetime.date trading-session label, not a timestamp")
    return value


def instant(value) -> pd.Timestamp:
    """Require an explicit timezone and preserve the database's microsecond precision."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None or stamp.nanosecond:
        raise ValueError("Expected timezone-aware timestamp, up to microseconds")
    return stamp.tz_convert("UTC")


def price(value, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (str, int, Decimal)):
        raise ValueError("Prices must be decimal strings, integers, or Decimal, not float")
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise ValueError("Invalid decimal price") from None
    if not result.is_finite() or result < 0 or (not allow_zero and result == 0) or result >= Decimal("1e20"):
        raise ValueError("Invalid decimal sign or value outside supported range")
    # Avoid excessive precision and database-side truncation. Never round silently.
    if result.as_tuple().exponent < -12:
        raise ValueError("Price precision exceeds 12 decimal places")
    return result


@dataclass(frozen=True)
class DailyBar:
    price_date: date
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    div_cash: Decimal = Decimal(0)
    split_factor: Decimal = Decimal(1)

    def __post_init__(self):
        session_date(self.price_date)
        for name in ("open", "high", "low", "close"):
            object.__setattr__(self, name, price(getattr(self, name)))
        object.__setattr__(self, "div_cash", price(self.div_cash, allow_zero=True))
        object.__setattr__(self, "split_factor", price(self.split_factor))
        if type(self.volume) is not int or not 0 <= self.volume <= 9223372036854775807:
            raise ValueError("Volume must be a nonnegative signed bigint")
        if self.high < max(self.open, self.close, self.low) or self.low > min(self.open, self.close):
            raise ValueError("Inconsistent OHLC bounds")

    @property
    def has_action(self):
        return self.div_cash != 0 or self.split_factor != 1

    def values(self):
        """Raw daily_price fields, excluding the linked action."""
        return (self.price_date, self.open, self.high, self.low, self.close, self.volume)


def validate_bars(bars):
    rows = sorted(list(bars), key=lambda bar: bar.price_date)
    if not rows:
        raise ValueError("An ingestion batch must contain at least one bar")
    if len({bar.price_date for bar in rows}) != len(rows):
        raise ValueError("Duplicate session date in batch")
    return rows
