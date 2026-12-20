"""Write a new CSV snapshot; never modify an existing snapshot or fill missing bars."""

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import mkdtemp

from .quality import session_report


def export_snapshot(store, output_dir, *, vendor, exchange, tickers, start, end, validate=False,
                    include_actions=False):
    tickers = tuple(tickers)
    scope = dict(vendor=vendor, exchange=exchange, tickers=tickers, start=start, end=end)
    records = store.query(**scope, include_actions=True) if include_actions else store.query(**scope)
    validation = (session_report(records, exchange=exchange, start=start, end=end)
                  if validate else "not performed; rows are not forward-filled")
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    # A crashed write remains visibly incomplete. Publish via directory rename only at the end.
    staging = Path(mkdtemp(prefix=".incomplete-", dir=root))
    manifest = {
        "format_version": 2 if include_actions else 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "vendor": vendor, "exchange": exchange, "price_basis": "raw", "currency": "USD",
        "requested_start": start.isoformat(), "requested_end": end.isoformat(),
        "date_semantics": "UTC midnight is a trading-date label, not an exchange timestamp",
        "calendar_validation": validation,
        "files": {},
    }
    if include_actions:
        manifest["corporate_actions"] = "div_cash per prior share and split_factor per session"
    for ticker, rows in records.items():
        path = staging / f"{ticker}.csv"
        with path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            extra = ["div_cash", "split_factor"] if include_actions else []
            writer.writerow(["datetime", "open", "high", "low", "close", "volume", *extra])
            for row in rows:
                fields = []
                if include_actions:
                    cash, factor = row[9:]
                    fields = [0, 1] if cash is None and factor is None else [cash, factor]
                writer.writerow([row[0].isoformat() + "T00:00:00Z", *row[1:6], *fields])
        manifest["files"][path.name] = {
            "sha256": sha256(path.read_bytes()).hexdigest(), "rows": len(rows),
            "first_session": rows[0][0].isoformat(), "last_session": rows[-1][0].isoformat(),
            "batch_ids": sorted({str(row[6]) for row in rows}),
            "exchange_timezone": rows[0][7],
        }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    destination = root / ("snapshot-" + staging.name.removeprefix(".incomplete-"))
    if destination.exists():
        raise FileExistsError("Snapshot destination already exists")
    staging.rename(destination)
    return destination
