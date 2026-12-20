"""Configuration is separate from strategy code and command-line entry points."""

from dataclasses import asdict, dataclass
from decimal import Decimal
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .universe import UniverseChange


def utc_timestamp(value) -> pd.Timestamp:
    """Naive input is explicitly interpreted as UTC; aware input is converted."""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError("timestamp must not be missing")
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _config_float(name, value) -> float:
    """Use the same finite Python float in account arithmetic and saved metadata."""
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal)):
        raise ValueError(f"{name} must be a real number")
    try:
        number = float(value)
    except (TypeError, OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must fit in a finite float") from exc
    if not isfinite(number) or (number == 0 and value != 0):
        raise ValueError(f"{name} must fit in a finite float")
    return number


@dataclass(frozen=True)
class BacktestConfig:
    csv_dir: str | Path
    symbol_list: tuple[str, ...]
    start_date: str | pd.Timestamp | None = None
    end_date: str | pd.Timestamp | None = None
    initial_capital: float = 100_000.0
    periods_per_year: float = 252.0
    base_quantity: int = 100
    lot_size: int = 1
    max_position_weight: float = 1.0
    commission_per_share: float = 0.013
    minimum_commission: float = 1.30
    slippage_bps: float = 0.0
    warmup_bars: int = 0
    alignment: str = "intersection"
    data_format: str = "standard"
    heartbeat: float = 0.0
    sessions: tuple[pd.Timestamp, ...] | None = None
    universe_changes: tuple["UniverseChange", ...] | None = None
    max_turnover: float | None = None

    def __post_init__(self):
        object.__setattr__(self, "csv_dir", Path(self.csv_dir).resolve())
        if isinstance(self.symbol_list, str):
            raise ValueError("symbol_list must be a sequence of symbols, e.g. ('AB',)")
        symbols = tuple(self.symbol_list)
        if not symbols or len(set(symbols)) != len(symbols):
            raise ValueError("symbol_list must contain unique symbols")
        if any(not isinstance(s, str) or not s or s in {".", ".."}
               or any(c in s for c in '/\\:') for s in symbols):
            raise ValueError("symbols must be plain file-name identifiers")
        reserved = {"datetime", "cash", "commission", "total", "returns",
                    "equity_curve", "drawdown", "reserved_cash", "available_cash"}
        if reserved.intersection(symbols):
            raise ValueError("symbol conflicts with an account column")
        object.__setattr__(self, "symbol_list", symbols)
        for name in ("start_date", "end_date"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, utc_timestamp(value))
        if self.start_date is not None and self.end_date is not None:
            if self.start_date > self.end_date:
                raise ValueError("start_date must not exceed end_date")
        positive = ("initial_capital", "periods_per_year", "max_position_weight")
        for name in (*positive, "commission_per_share", "minimum_commission", "slippage_bps",
                     "heartbeat", "max_turnover"):
            value = getattr(self, name)
            if name == "max_turnover" and value is None:
                continue
            number = _config_float(name, value)
            if name in positive and number <= 0:
                raise ValueError(f"{name} must be finite and positive")
            if number < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            # Check the supplied fraction before rounding it to the account precision.
            if name in ("max_position_weight", "max_turnover") and value > 1:
                raise ValueError(f"{name} must be at most one")
            object.__setattr__(self, name, number)
        if self.slippage_bps >= 10_000:
            raise ValueError("slippage_bps must be less than 10000")
        for name in ("base_quantity", "lot_size", "warmup_bars"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "warmup_bars" else 1):
                raise ValueError(f"invalid {name}")
        if self.base_quantity < self.lot_size:
            raise ValueError("base_quantity must be at least lot_size")
        if self.alignment not in {"intersection", "strict", "union"}:
            raise ValueError("alignment must be intersection, strict or union")
        if self.alignment == "union" and self.data_format != "standard":
            raise ValueError("union requires standard daily bars")
        if self.universe_changes is not None:
            from .universe import UniverseChange

            changes = tuple(self.universe_changes)
            if self.alignment != "union" or not all(isinstance(c, UniverseChange) for c in changes):
                raise ValueError("Expected UniverseChange entries with union alignment")
            object.__setattr__(self, "universe_changes", changes)
        if self.sessions is not None:
            if self.alignment != "union":
                raise ValueError("Explicit sessions require union alignment")
            days = pd.DatetimeIndex([utc_timestamp(t) for t in self.sessions])
            if (days.empty or days.has_duplicates or not days.is_monotonic_increasing
                    or not days.equals(days.normalize())):
                raise ValueError("Expected strictly increasing UTC-midnight sessions")
            object.__setattr__(self, "sessions", tuple(days))
        if self.data_format not in {"standard", "hft"}:
            raise ValueError("data_format must be standard or hft")

    def to_dict(self) -> dict:
        result = asdict(self)
        result["csv_dir"] = str(self.csv_dir)
        for name in ("start_date", "end_date"):
            if result[name] is not None:
                result[name] = result[name].isoformat()
        if self.sessions is not None:
            result["sessions"] = [t.isoformat() for t in self.sessions]
        for change in result["universe_changes"] or ():
            for key in ("effective", "known_on"):
                change[key] = change[key].isoformat()
        return result

