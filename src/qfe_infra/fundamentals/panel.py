"""Materialize filing events on an existing trading calendar without backfilling."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..universe import MarketPanel
from .statements import AMOUNTS, fingerprint, validated

FLOWS = AMOUNTS[:4]
PRIOR = ("revenue", "net_income", "assets", "equity")


@dataclass
class Fundamentals:
    panel: MarketPanel
    audit: pd.DataFrame


def _snapshot(known):
    latest = max(known)
    quarters = [known.get(latest - offset) for offset in range(5)]
    current, prior = quarters[0], quarters[-1]
    values = {name: getattr(current, name) for name in AMOUNTS}
    for name in FLOWS:
        amounts = [getattr(row, name) if row else None for row in quarters[:4]]
        values[name + "_ttm"] = sum(amounts) if None not in amounts else None
    for name in PRIOR:
        values[name + "_prior_year"] = getattr(prior, name) if prior else None
    trace = {f"filing_lag_{i}": row.filing_id if row else None for i, row in enumerate(quarters)}
    trace.update(period_end=current.period_end, fiscal_year=current.fiscal_year,
                 quarter=current.quarter, known_at=current.known_at,
                 last_update=max(row.known_at for row in quarters if row))
    return values, trace


def attach_statements(panel, rows, *, max_age_days=180):
    """Expose reports strictly after their UTC availability date, in calendar days."""
    if type(max_age_days) is not int or max_age_days < 1:
        raise ValueError("Expected positive maximum statement age")
    if "fundamentals" in panel.metadata:
        raise ValueError("Panel already contains statements")
    rows = validated(rows)
    days = panel.sessions
    events = {symbol: defaultdict(list) for symbol in panel.symbols}
    for row in rows:
        if row.symbol not in events:
            raise ValueError(f"Unknown statement symbol: {row.symbol}")
        pos = days.searchsorted(row.known_at, side="right")
        if pos < len(days):
            events[row.symbol][pos].append(row)

    names = list(AMOUNTS) + [n + "_ttm" for n in FLOWS] + [n + "_prior_year" for n in PRIOR]
    arrays = {n: np.full((len(days), len(events)), np.nan) for n in names}
    audits = []
    for col, (symbol, changes) in enumerate(events.items()):
        known = {}
        columns = ["period_end", "fiscal_year", "quarter", "known_at", "last_update",
                   *(f"filing_lag_{i}" for i in range(5))]
        trace = pd.DataFrame(index=days, columns=columns, dtype=object)
        trace["age_days"] = np.nan
        trace["symbol"] = symbol
        trace["status"] = "unavailable"
        starts = sorted(changes)
        for start, stop in zip(starts, starts[1:] + [len(days)]):
            for row in changes[start]:
                old = known.get(row.ordinal)
                if old is None or row.published_at > old.published_at:
                    known[row.ordinal] = row
            values, record = _snapshot(known)
            end = pd.Timestamp(record["period_end"], tz="UTC")
            age = (days[start:stop] - end).days
            fresh = age <= max_age_days
            for name, value in values.items():
                if value is not None:
                    arrays[name][start:stop, col] = np.where(fresh, value, np.nan)
            dates = days[start:stop]
            trace.loc[dates, "status"] = np.where(fresh, "available", "stale")
            trace.loc[dates, "age_days"] = age
            for key, value in record.items():
                trace.loc[dates, key] = value
        audits.append(trace)
    audit = pd.concat(audits).set_index("symbol", append=True)
    grid = pd.MultiIndex.from_product([days, panel.symbols], names=["datetime", "symbol"])
    metadata = dict(sha256=fingerprint(rows), versions=len(rows), max_age_days=max_age_days,
                    policy="next_utc_session_v1")
    columns = pd.Index(panel.symbols, name="symbol")
    fields = {"fin_" + n: pd.DataFrame(a, index=days, columns=columns) for n, a in arrays.items()}
    enriched = panel._with_fields(fields, fundamentals=metadata)
    return Fundamentals(enriched, audit.reindex(grid))
