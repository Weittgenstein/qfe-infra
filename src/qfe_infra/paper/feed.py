"""Phase 22. Host-clock admission of a single paper account's market frames."""
from datetime import datetime, time, timedelta, timezone
from decimal import localcontext
import json
from pathlib import Path
import re
from typing import Iterator

from pydantic import AwareDatetime, field_validator, model_validator

from ..accounts.common import dollars
from .contract import Frame, Message


MAX_LINE_BYTES = 65_536
_INSTANT = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})"
)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Delivery(Message):
    frame: Frame
    received_at: AwareDatetime

    @field_validator("received_at")
    @classmethod
    def utc(cls, stamp):
        return stamp.astimezone(timezone.utc)

    @model_validator(mode="after")
    def chronology(self):
        if self.received_at < self.frame.at:
            raise ValueError("Receipt precedes publication")
        return self


def _clock(as_of, max_age_seconds):
    if (not isinstance(as_of, datetime) or as_of.utcoffset() is None
            or type(max_age_seconds) is not int or max_age_seconds <= 0):
        raise ValueError("Expected an aware as_of and positive integer age limit")
    return as_of.astimezone(timezone.utc)


def freshness(frame: Frame, *, as_of: datetime, max_age_seconds: int) -> bool:
    """Publication age, inclusive at the boundary. A repeated receipt never resets it."""
    now = _clock(as_of, max_age_seconds)
    age = now - Frame.model_validate(frame).at
    return 0 <= age.total_seconds() <= max_age_seconds


def admit(history: tuple[Frame, ...], delivery: Delivery, *, as_of: datetime, max_age_seconds: int) -> str:
    """Classify against an already verified contiguous prefix. The host persists admissions."""
    try:
        now = _clock(as_of, max_age_seconds)
        if not isinstance(delivery, Delivery) or not isinstance(history, tuple):
            return "invalid"
        event = Delivery.model_validate(delivery)
        if event.received_at > now:
            return "future"
        frame = event.frame
        if history and (not isinstance(history[-1], Frame) or history[-1].seq != len(history)):
            return "invalid"
        if frame.seq <= len(history):
            return "duplicate" if history[frame.seq-1] == frame else "conflict"
        if frame.seq != len(history)+1:
            return "gap"
        if frame.kind != ("open" if frame.seq % 2 else "close"):
            return "invalid"
        if history:
            previous = Frame.model_validate(history[-1])
            if (frame.at <= previous.at or frame.kind == previous.kind
                    or (frame.kind == "close") != (frame.day == previous.day)
                    or tuple(dict(frame.prices)) != tuple(dict(previous.prices))):
                return "invalid"
        if not freshness(frame, as_of=now, max_age_seconds=max_age_seconds):
            return "stale"
        return "accepted"
    except (ValueError, OverflowError):
        return "invalid"


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def read_stream(path: str | Path) -> Iterator[Delivery]:
    """Read a finite UTF-8 JSONL stream lazily. Do not skip malformed or missing rows."""
    with Path(path).open("rb") as reader:
        number = 0
        while raw := reader.readline(MAX_LINE_BYTES+1):
            number += 1
            if len(raw) > MAX_LINE_BYTES:
                raise ValueError(f"Oversized delivery at line {number}")
            try:
                # Strict JSON datetime validation alone also guesses epoch units and
                # truncates sub-microsecond instants, potentially changing event order.
                obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
                if not all(_INSTANT.fullmatch(t) for t in (obj["frame"]["at"], obj["received_at"])):
                    raise ValueError("Expected explicit ISO timestamps")
                delivery = Delivery.model_validate_json(raw)
            except (KeyError, TypeError, ValueError, RecursionError, OverflowError):
                raise ValueError(f"Invalid delivery at line {number}") from None
            yield delivery


def _delivery(seq, kind, at, values, capacity=()):
    with localcontext(prec=32):
        prices = tuple((key, int(dollars(str(value))*100)) for key, value in sorted(values.items()))
    frame = Frame(seq=seq, kind=kind, at=at, prices=prices, capacity=capacity)
    return Delivery(frame=frame, received_at=frame.at+timedelta(seconds=1))


def synthetic_stream(seed=21401, periods=22) -> Iterator[Delivery]:
    """Replay Phase 21D weekdays, exposing a close only after yielding its open."""
    from ..accounts.sleeves import synthetic

    if type(seed) is not int or seed < 0 or type(periods) is not int or periods < 1:
        raise ValueError("Expected a nonnegative seed and positive period count")
    with localcontext(prec=32):
        sessions = synthetic(seed=seed, periods=periods)
    for i, session in enumerate(sessions):
        opening = datetime.combine(session.day, time(14, 30), timezone.utc)
        closing = datetime.combine(session.day, time(21), timezone.utc)
        yield _delivery(2*i+1, "open", opening, session.opens, tuple(sorted(session.capacity.items())))
        yield _delivery(2*i+2, "close", closing, session.closes)


def historical_stream(path: str | Path, *, start, end) -> Iterator[Delivery]:
    """Replay action-free USD sessions with synthetic publication and receipt times."""
    from ..universe import MarketPanel
    from ..universe.membership import session_label

    panel = MarketPanel.from_snapshot(path)
    if not all(source["action_columns"] for source in panel.metadata["sources"].values()):
        raise ValueError("Require a snapshot with explicit corporate action columns")
    import exchange_calendars as xc

    start, end = session_label(start), session_label(end)
    days = panel.sessions
    if start > end or start not in days or end not in days:
        raise ValueError("Expected an inclusive window of snapshot sessions")
    # Use the same US equity calendar as datasets.calendar.expected_sessions.
    calendar = xc.get_calendar("XNYS", start=start.date()-timedelta(days=7),
                               end=end.date()+timedelta(days=7))
    for i, day in enumerate(days[(days >= start) & (days <= end)]):
        dividends = panel.history("div_cash", as_of=day).loc[day]
        splits = panel.history("split_factor", as_of=day).loc[day]
        if dividends.isna().any() or splits.isna().any():
            raise ValueError("Missing market observation")
        if dividends.ne(0).any() or splits.ne(1).any():
            raise ValueError("Paper frames do not support corporate actions")
        for offset, kind in enumerate(("open", "close"), start=1):
            stamp = calendar.schedule.at[day.tz_localize(None), kind].to_pydatetime()
            prices = panel.history(kind, as_of=day).loc[day]
            yield _delivery(2*i+offset, kind, stamp, prices)
