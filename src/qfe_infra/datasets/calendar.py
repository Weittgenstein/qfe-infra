"""US equity dates and explicit overnight trading and clearing calendars."""

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, timedelta
from types import MappingProxyType
from zoneinfo import ZoneInfo

import pandas as pd

from .models import identifier, instant, session_date

US_EXCHANGES = ("XNYS", "XNAS", "ARCX", "XASE")


def expected_sessions(exchange, start, end):
    if exchange not in US_EXCHANGES:
        raise ValueError(f"Unsupported calendar for {exchange}")
    if session_date(start) > session_date(end):
        raise ValueError("Start date must not exceed end date")
    try:
        import exchange_calendars as xc
    except ImportError:
        raise RuntimeError('Install the database extra: pip install -e ".[database]"') from None

    # Pad both ends so single dates and holiday-only ranges work too.
    try:
        calendar = xc.get_calendar("XNYS", start=start - timedelta(days=7),
                                   end=end + timedelta(days=7))
    except OverflowError:
        raise ValueError("Dates outside supported calendar range") from None
    return {day for day in calendar.sessions.date if start <= day <= end}


@dataclass(frozen=True)
class TradingSession:
    day: date
    opens_at: pd.Timestamp
    closes_at: pd.Timestamp

    def __post_init__(self):
        session_date(self.day)
        for key in ("opens_at", "closes_at"):
            object.__setattr__(self, key, instant(getattr(self, key)))
        if self.opens_at >= self.closes_at:
            raise ValueError("Expected open before close")


class FuturesCalendar:
    """A fixed schedule. Missing trading dates are closed, missing clearing dates have no mark."""

    def __init__(self, venue, calendar, timezone, sessions, settlements):
        self.venue = identifier(venue)
        self.calendar = identifier(calendar)
        self.timezone = ZoneInfo(timezone)
        trading = {}
        previous = None
        for s in sorted(sessions, key=lambda s: s.day):
            if s.day in trading or (previous and previous.closes_at > s.opens_at):
                raise ValueError("Duplicate or overlapping trading sessions")
            if s.closes_at.tz_convert(self.timezone).date() != s.day:
                raise ValueError("Expected a venue-local closing date")
            trading[s.day] = previous = s
        marks = {}
        for day, stamp in sorted(settlements.items()):
            mark = instant(stamp)
            if mark.tz_convert(self.timezone).date() != session_date(day):
                raise ValueError("Expected a venue-local settlement date")
            if day in trading and mark <= trading[day].opens_at:
                raise ValueError("Settlement must follow the session open")
            marks[day] = mark
        if not trading or not marks:
            raise ValueError("Expected trading and settlement calendars")
        self.sessions = MappingProxyType(trading)
        self.settlements = MappingProxyType(marks)
        self.days = tuple(trading)
        self._opens = tuple(s.opens_at for s in trading.values())

    def session(self, day) -> TradingSession:
        if session_date(day) not in self.sessions:
            raise ValueError(f"{day}: no trading session")
        return self.sessions[day]

    def session_at(self, when) -> TradingSession:
        """Map [open, close) to its venue date without bridging breaks or holidays."""
        stamp = instant(when)
        index = bisect_right(self._opens, stamp)
        if index:
            session = self.sessions[self.days[index - 1]]
            if stamp < session.closes_at:
                return session
        raise ValueError(f"{stamp}: outside trading hours")
