"""Exact USD prices and opening corporate actions for the v2 paper account."""
import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from io import StringIO
import json
from math import gcd
from pathlib import Path
import re
from typing import Annotated, Iterator, Literal

from pydantic import AwareDatetime, Field, field_validator, model_validator

from ..datasets.calendar import expected_sessions
from ..datasets.models import DailyBar, identifier, validate_bars
from ..universe.membership import session_label
from .contract import Message, Positive, Quantity, Symbol, _symbols
from .feed import MAX_LINE_BYTES, _INSTANT, _unique

USD = 10**12
CENT = USD//100
# Same per-share bounds as datasets.models.price. Account totals use Python integers.
Price = Annotated[int, Field(gt=0, lt=10**32)]
Proceeds = Annotated[int, Field(ge=0, lt=10**32)]
RatioTerm = Annotated[int, Field(gt=0, lt=10**32)]
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_HEADER = ["datetime", "open", "high", "low", "close", "volume", "div_cash", "split_factor"]


def units(value: str | Decimal | int) -> int:
    """Convert signed dollars to integer atoms, with no binary floats or rounding."""
    if type(value) is int:
        return value*USD
    if type(value) is str and _NUMBER.fullmatch(value):
        try:
            value = Decimal(value)
        except InvalidOperation:
            raise ValueError("Invalid decimal amount") from None
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError("Expected a finite decimal dollar amount")
    if not value:
        return 0
    # Check exponents before expanding untrusted scientific notation to integers.
    if not -12 <= value.adjusted() <= 4095:
        raise ValueError("Dollar amount outside supported precision")
    numerator, denominator = value.as_integer_ratio()
    atoms, remainder = divmod(numerator*USD, denominator)
    if remainder:
        raise ValueError("Not an integral number of USD atoms")
    return atoms


def dollars(atoms: int) -> Decimal:
    """Build an exact Decimal even if the caller changed precision or rounding."""
    if type(atoms) is not int:
        raise ValueError("Expected integer USD atoms")
    sign, digits, _ = Decimal(atoms).as_tuple()
    return Decimal((sign, digits, -12))


class Action(Message):
    """Dividend per prior share, then numerator new shares per denominator prior shares."""
    symbol: Symbol
    dividend: Proceeds = 0
    numerator: RatioTerm = 1
    denominator: RatioTerm = 1

    @model_validator(mode="after")
    def validate_terms(self):
        identifier(self.symbol)
        if gcd(self.numerator, self.denominator) != 1:
            raise ValueError("Expected a reduced split ratio")
        if not self.dividend and self.numerator == self.denominator:
            raise ValueError("Empty corporate action")
        return self


class Tick(Message):
    seq: Positive
    kind: Literal["open", "close"]
    at: AwareDatetime
    received_at: AwareDatetime
    prices: tuple[tuple[Symbol, Price], ...] = ()
    actions: tuple[Action, ...] = ()
    suspended: tuple[Symbol, ...] = ()
    exits: tuple[tuple[Symbol, Proceeds | None], ...] = ()
    members: tuple[Symbol, ...] | None = None
    capacity: tuple[tuple[Symbol, Quantity], ...] = ()

    @field_validator("at", "received_at")
    @classmethod
    def utc(cls, stamp: datetime):
        if getattr(stamp, "nanosecond", 0):
            raise ValueError("Expected at most microsecond precision")
        return stamp.astimezone(timezone.utc)

    @model_validator(mode="after")
    def market(self):
        if self.received_at < self.at:
            raise ValueError("Receipt precedes publication")
        if self.kind == "close" and (self.actions or self.exits or self.capacity):
            raise ValueError("Actions, exits and capacity require an open")
        prices = set(_symbols(self.prices))
        actions = set(_symbols((a.symbol, a) for a in self.actions))
        halted = set(_symbols((s, None) for s in self.suspended))
        exits = set(_symbols(self.exits))
        members = set(_symbols((s, None) for s in self.members or ()))
        if len(prices | actions | halted | exits | members) > 256:
            raise ValueError("Too many symbols")
        if exits & (actions | halted | prices):
            raise ValueError("Ambiguous exit terms")
        if not set(_symbols(self.capacity)) <= prices or any(q and s in halted for s, q in self.capacity):
            raise ValueError("Positive capacity requires a non-suspended opening quote")
        return self

    @property
    def day(self) -> date:
        return self.at.date()


def read_ticks(path: str | Path) -> Iterator[Tick]:
    """Consume one bounded, strictly typed JSON delivery at a time."""
    with Path(path).open("rb") as stream:
        line = 0
        while raw := stream.readline(MAX_LINE_BYTES+1):
            line += 1
            if len(raw) > MAX_LINE_BYTES:
                raise ValueError(f"Oversized tick at line {line}")
            try:
                obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
                if not all(_INSTANT.fullmatch(obj[key]) for key in ("at", "received_at")):
                    raise ValueError("Expected explicit ISO timestamps")
                event = Tick.model_validate_json(raw)
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                raise ValueError(f"Invalid tick at line {line}") from None
            yield event


def _bars(path, entry, sessions):
    """Validate the same bytes we parse. Do not use float-valued panel matrices."""
    raw = path.read_bytes()
    if not isinstance(entry, dict) or entry.get("sha256") != sha256(raw).hexdigest():
        raise ValueError("Snapshot checksum mismatch")
    rows = csv.reader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    if next(rows, None) != _HEADER:
        raise ValueError("Expected a format 2 daily CSV header")
    bars = []
    for row in rows:
        if (len(row) != len(_HEADER) or not re.fullmatch("[0-9]+", row[5])
                or not all(_NUMBER.fullmatch(v) for v in row[1:5]+row[6:])):
            raise ValueError("Malformed daily bar")
        day = session_label(row[0]).date()
        if day not in sessions:
            raise ValueError("Bar outside snapshot sessions")
        bars.append(DailyBar(day, *row[1:5], int(row[5]), *row[6:]))
    if type(entry.get("rows")) is not int or entry["rows"] != len(bars):
        raise ValueError("Snapshot row count mismatch")
    if bars:
        bars = validate_bars(bars)
        for field, bar in (("first_session", bars[0]), ("last_session", bars[-1])):
            if field in entry and entry[field] != bar.price_date.isoformat():
                raise ValueError("Snapshot session bounds mismatch")
    return {bar.price_date: bar for bar in bars}


def ticks(snapshot: str | Path, start=None, end=None) -> Iterator[Tick]:
    """Replay a raw USD v2 export on the complete project US equity calendar."""
    import exchange_calendars as xc

    root = Path(snapshot)
    info = json.loads((root/"manifest.json").read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if (not isinstance(info, dict) or type(info.get("format_version")) is not int
            or info["format_version"] != 2 or info.get("currency") != "USD"
            or info.get("price_basis") != "raw" or not isinstance(info.get("files"), dict)
            or not 1 <= len(info["files"]) <= 256):
        raise ValueError("Expected a raw USD format 2 snapshot")
    try:
        first = session_label(info["requested_start"]).date()
        last = session_label(info["requested_end"]).date()
        sessions = expected_sessions(info["exchange"], first, last)
        data = {}
        for name, entry in sorted(info["files"].items(), key=lambda pair: pair[0][:-4]):
            symbol = identifier(name[:-4])
            if not name.endswith(".csv") or (root/name).is_symlink():
                raise ValueError("Expected a local symbol CSV")
            data[symbol] = _bars(root/name, entry, sessions)
    except (KeyError, TypeError, csv.Error):
        raise ValueError("Malformed snapshot metadata or CSV") from None
    if not sessions:
        raise ValueError("Snapshot has no sessions")
    begin = min(sessions) if start is None else session_label(start).date()
    finish = max(sessions) if end is None else session_label(end).date()
    if begin > finish or begin not in sessions or finish not in sessions:
        raise ValueError("Expected an inclusive window of snapshot sessions")
    calendar = xc.get_calendar("XNYS", start=first-timedelta(days=7), end=last+timedelta(days=7))
    for i, day in enumerate(sorted(d for d in sessions if begin <= d <= finish)):
        current = [(s, bars[day]) for s, bars in data.items() if day in bars]
        actions = []
        for symbol, bar in current:
            if bar.has_action:
                numerator, denominator = bar.split_factor.as_integer_ratio()
                actions.append(Action(symbol=symbol, dividend=units(bar.div_cash),
                                      numerator=numerator, denominator=denominator))
        at = calendar.session_open(day).to_pydatetime()
        yield Tick(seq=2*i+1, kind="open", at=at, received_at=at+timedelta(seconds=1),
                   prices=tuple((s, units(b.open)) for s, b in current), actions=tuple(actions))
        at = calendar.session_close(day).to_pydatetime()
        yield Tick(seq=2*i+2, kind="close", at=at, received_at=at+timedelta(seconds=1),
                   prices=tuple((s, units(b.close)) for s, b in current))
