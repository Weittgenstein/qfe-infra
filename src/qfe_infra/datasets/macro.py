"""Vintage-aware observations, scheduled news and dated Treasury inputs."""
from dataclasses import dataclass
from datetime import date, timedelta
from math import isfinite

import numpy as np
import pandas as pd

from ..fundamentals.statements import _instant
from .models import session_date
from .providers.public import read_archive


def _check(value):
    if isinstance(value, bool) or not isfinite(value):
        raise ValueError("Expected finite value")


def _day_end(day):
    return pd.Timestamp(day + timedelta(days=1), tz="America/New_York").tz_convert("UTC")


@dataclass(frozen=True)
class Observation:
    series: str
    period: date
    value: float | None
    unit: str
    release: pd.Timestamp | None
    available: pd.Timestamp
    ingested: pd.Timestamp
    revision: str
    source: str
    valid_until: pd.Timestamp | None = None

    def __post_init__(self):
        session_date(self.period)
        if not all((self.unit, self.series, self.revision, self.source)):
            raise ValueError("Missing observation provenance")
        if self.value is not None:
            _check(self.value)
        for field in ("release", "available", "ingested", "valid_until"):
            if getattr(self, field) is not None:
                object.__setattr__(self, field, _instant(getattr(self, field)))
        if self.available is None or self.ingested is None:
            raise ValueError("Missing observation clock")
        if self.valid_until is not None and self.valid_until <= self.available:
            raise ValueError("Invalid vintage interval")

    @property
    def known(self):
        return max(self.release or self.available, self.available)


def vintage(rows, as_of, *, local=False):
    """Latest visible revision per reference period. Optionally require local receipt."""
    cutoff = _instant(as_of)
    selected, seen = {}, set()
    for row in rows:
        if row.known > cutoff or (local and row.ingested > cutoff):
            continue
        key = row.series, row.period
        old = selected.get(key)
        if (key, row.available) in seen or (old and old.unit != row.unit):
            raise ValueError("Incompatible or ambiguous vintage")
        seen.add((key, row.available))
        if old is None or row.available > old.available:
            selected[key] = row
    return {k: r for k, r in selected.items() if r.valid_until is None or cutoff < r.valid_until}


def fred(path, unit, *, releases=None):
    """FRED observations output_type=1. Retain the bounded ALFRED validity window."""
    meta, data = read_archive(path, "fred")
    params = meta["params"]
    if (int(data["output_type"]) != 1 or int(data.get("offset", 0)) != 0
            or data.get("units", "lin") != "lin" or len(data["observations"]) != int(data["count"])):
        raise ValueError("Incomplete vintage response")
    series = params["series_id"]
    rows = []
    for raw in data["observations"]:
        period = date.fromisoformat(raw["date"])
        first = date.fromisoformat(raw["realtime_start"])
        last = date.fromisoformat(raw["realtime_end"])
        if not (params["observation_start"] <= str(period) <= params["observation_end"]
                and params["realtime_start"] <= str(first) <= str(last) <= params["realtime_end"]):
            raise ValueError("Outside requested observation/vintage range")
        # Conservative endpoints: unknown intraday revision on the following date.
        until = None if last == date.max else _day_end(last)
        if until is not None:
            until = until.tz_convert("America/New_York") + pd.DateOffset(days=1)
        value = None if raw["value"] == "." else float(raw["value"])
        release = (releases or {}).get((period, first))
        rows.append(Observation(series, period, value, unit, release, _day_end(first),
                                meta["ingested_at"], str(first), "FRED:" + meta["sha256"], until))
    return rows


@dataclass(frozen=True)
class Consensus:
    series: str
    period: date
    unit: str
    estimate: float
    recorded: pd.Timestamp
    source: str

    def __post_init__(self):
        session_date(self.period)
        _check(self.estimate)
        if not self.source:
            raise ValueError("Missing consensus source")
        object.__setattr__(self, "recorded", _instant(self.recorded))


def event_calendar(events, estimates, closes, *, as_of):
    """Align released surprises to the first supplied session close with public data."""
    cutoff = _instant(as_of)
    timeline = pd.DatetimeIndex([_instant(t) for t in closes])
    if timeline.empty or not timeline.is_monotonic_increasing or timeline.has_duplicates:
        raise ValueError("Need strictly increasing session closes")
    by_key = {}
    for estimate in estimates:
        key = estimate.series, estimate.period, estimate.unit
        found = by_key.setdefault(key, {})
        if estimate.recorded in found:
            raise ValueError("Ambiguous consensus")
        found[estimate.recorded] = estimate
    result = []
    seen = set()
    for event in events:
        if event.release is None:
            raise ValueError("Exact release instant required for surprises")
        key = event.series, event.period, event.unit
        if key in seen:
            raise ValueError("Supply one release per reference period")
        seen.add(key)
        candidates = by_key.get(key, {})
        if candidates and max(candidates) >= event.release:
            raise ValueError("Consensus at or after announcement")
        idx = timeline.searchsorted(event.known, side="left")
        if idx == len(timeline) or timeline[idx] > cutoff:
            continue
        snapshot = candidates[max(candidates)] if candidates else None
        surprise = None
        if snapshot and event.value is not None:
            surprise = event.value - snapshot.estimate
        result.append(dict(session_close=timeline[idx], observation=event,
                           consensus=snapshot, surprise=surprise))
    if by_key.keys() - seen:
        raise ValueError("Unmatched consensus series, period or unit")
    return sorted(result, key=lambda row: row["session_close"])


TENORS = {"DGS1MO": 1, "DGS3MO": 3, "DGS6MO": 6, "DGS1": 12, "DGS2": 24,
          "DGS3": 36, "DGS5": 60, "DGS7": 84, "DGS10": 120, "DGS20": 240, "DGS30": 360}


@dataclass(frozen=True)
class TreasuryCurve:
    period: date
    as_of: pd.Timestamp
    nodes: tuple[Observation, ...]
    compounding: str
    day_count: str
    quote_type: str = "constant_maturity_yield"

    def __post_init__(self):
        session_date(self.period)
        object.__setattr__(self, "as_of", _instant(self.as_of))
        if not self.day_count or not self.compounding or self.quote_type != "constant_maturity_yield":
            raise ValueError("Missing or inconsistent quote conventions")
        if len(self.nodes) < 2 or len({r.series for r in self.nodes}) != len(self.nodes):
            raise ValueError("Need distinct dated tenors")
        for row in self.nodes:
            if (row.period != self.period or row.series not in TENORS or row.unit != "percent"
                    or row.value is None or row.known > self.as_of
                    or (row.valid_until is not None and self.as_of >= row.valid_until)):
                raise ValueError("Invalid Treasury node")

    def yield_decimal(self, months):
        _check(months)
        points = sorted((TENORS[r.series], r.value / 100) for r in self.nodes)
        if not points[0][0] <= months <= points[-1][0]:
            raise ValueError("No curve extrapolation")
        x, y = zip(*points)
        return float(np.interp(months, x, y))
