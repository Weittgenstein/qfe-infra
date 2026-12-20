"""Normalized, whole-quarter USD statement versions with two information clocks."""

import csv
from dataclasses import asdict, dataclass, fields
from datetime import date
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

import pandas as pd

from ..datasets.models import instant as _instant


@dataclass(frozen=True)
class Statement:
    symbol: str
    filing_id: str
    fiscal_year: int
    quarter: int
    period_end: date
    published_at: pd.Timestamp
    available_at: pd.Timestamp
    revenue: float | None = None
    net_income: float | None = None
    operating_cash_flow: float | None = None
    capex: float | None = None
    assets: float | None = None
    liabilities: float | None = None
    equity: float | None = None

    def __post_init__(self):
        for key in (self.symbol, self.filing_id):
            if not isinstance(key, str) or not key or key.strip() != key:
                raise ValueError("Expected nonempty symbol and filing ID")
        if (type(self.fiscal_year) is not int or not 1 <= self.fiscal_year <= 9999
                or type(self.quarter) is not int or not 1 <= self.quarter <= 4):
            raise ValueError("Invalid fiscal year or quarter")
        if type(self.period_end) is not date:
            raise ValueError("Expected a period end date")
        for name in ("published_at", "available_at"):
            object.__setattr__(self, name, _instant(getattr(self, name)))
        if self.published_at.date() < self.period_end:
            raise ValueError("Publication precedes period end")
        for name in AMOUNTS:
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isfinite(value):
                    raise ValueError(f"Invalid {name}")
                object.__setattr__(self, name, float(value))
        if self.capex is not None and self.capex < 0:
            raise ValueError("Use positive capex outflows")

    @property
    def known_at(self):
        return max(self.published_at, self.available_at)

    @property
    def ordinal(self):
        return self.fiscal_year * 4 + self.quarter - 1

    def record(self):
        return dict(asdict(self), period_end=self.period_end.isoformat(),
                    published_at=self.published_at.isoformat(), available_at=self.available_at.isoformat())


COLUMNS = tuple(f.name for f in fields(Statement))
AMOUNTS = COLUMNS[7:]


def require_filing(row):
    """Reject forecasts even after normalization to the legacy filing schema."""
    if getattr(row, "projected", False) or row.filing_id == f"projection-{row.fiscal_year}Q{row.quarter}":
        raise ValueError("Pro forma accounts cannot enter a filing history")


def validated(rows):
    """Canonical order. Never resolve conflicting period identities by file order."""
    rows = sorted(rows, key=lambda r: (r.symbol, r.known_at, r.ordinal, r.published_at))
    periods, ids, releases = {}, set(), set()
    for row in rows:
        require_filing(row)
        period = row.symbol, row.ordinal
        version = period, row.filing_id
        disclosure = period, row.published_at
        if version in ids or disclosure in releases:
            raise ValueError("Duplicate statement version or ambiguous publication")
        ids.add(version)
        releases.add(disclosure)
        if periods.setdefault(period, row.period_end) != row.period_end:
            raise ValueError("Inconsistent period end across versions")
    keys = sorted(periods)
    for left, right in zip(keys, keys[1:]):
        if left[0] == right[0] and periods[left] >= periods[right]:
            raise ValueError("Period ends must increase with fiscal quarters")
    return rows


def fingerprint(rows):
    return sha256(json.dumps([r.record() for r in validated(rows)], sort_keys=True).encode()).hexdigest()


def read_statements(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if sorted(reader.fieldnames or []) != sorted(COLUMNS):
            raise ValueError("Expected exact quarterly USD statement columns")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("Wrong number of statement columns")
            row["period_end"] = date.fromisoformat(row["period_end"])
            for name in ("fiscal_year", "quarter"):
                row[name] = int(row[name])
            for name in AMOUNTS:
                row[name] = float(row[name]) if row[name] else None
            rows.append(Statement(**row))
        return validated(rows)


def write_statements(rows, path):
    rows = validated(rows)
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(r.record() for r in rows)
