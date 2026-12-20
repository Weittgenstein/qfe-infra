"""Read-only session checks for daily rows returned by MarketStore.query."""

from importlib.metadata import version

from .calendar import expected_sessions


def session_report(records, *, exchange, start, end):
    expected = expected_sessions(exchange, start, end)
    symbols = {}
    for ticker, rows in records.items():
        actual = {row[0] for row in rows}
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        symbols[ticker] = {
            "expected": len(expected), "actual": len(actual),
            "missing": [day.isoformat() for day in missing],
            "unexpected": [day.isoformat() for day in unexpected],
            "coverage": len(actual & expected) / len(expected) if expected else None,
            "status": "WARNING" if missing or unexpected else "PASS",
        }
    return {
        "calendar": "XNYS", "exchange_calendars_version": version("exchange-calendars"),
        "exchange": exchange, "start": start.isoformat(), "end": end.isoformat(),
        "symbols": symbols,
        "status": "WARNING" if any(s["status"] == "WARNING" for s in symbols.values()) else "PASS",
    }
