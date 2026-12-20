"""Archive before normalization. Store raw prices and reported events atomically."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from .models import identifier, session_date
from .providers.tiingo import TiingoError, normalize


def ingest_tiingo(client, store, *, ticker, start, end, expected_exchange=None,
                  archive_root="market_data/raw/tiingo"):
    identifier(ticker)
    session_date(start)
    session_date(end)
    if start > end:
        raise ValueError("Start must not exceed end")
    if end >= datetime.now(ZoneInfo("America/New_York")).date():
        raise ValueError("Use an end date before the current New York date; today's EOD may be incomplete")
    run_id = uuid4().hex
    archive = Path(archive_root).resolve() / run_id
    archive.mkdir(parents=True, exist_ok=False)
    manifest = {
        "format_version": 1, "provider": "TIINGO", "ticker": ticker,
        "start": start.isoformat(), "end": end.isoformat(), "price_basis": "raw",
        "created_at": datetime.now(timezone.utc).isoformat(), "files": {}, "status": "incomplete",
        "date_semantics": "provider UTC-midnight session labels; no New York date conversion",
    }
    # A single manifest is finalized once; incomplete downloads are identifiable by its absence.
    try:
        metadata = client.fetch(ticker)
        (archive / "metadata.json").write_bytes(metadata)
        manifest["files"]["metadata.json"] = sha256(metadata).hexdigest()
        prices = client.fetch(ticker, start=start, end=end)
        (archive / "prices.json").write_bytes(prices)
        manifest["files"]["prices.json"] = sha256(prices).hexdigest()
        exchange, bars, actions = normalize(metadata, prices, ticker=ticker, start=start, end=end)
        manifest.update({"exchange": exchange, "rows": len(bars), "corporate_actions": actions})
        if expected_exchange is not None and exchange != expected_exchange:
            raise TiingoError("Provider exchange does not match requested exchange")
        result = store.ingest(
            vendor="TIINGO", exchange=exchange, ticker=ticker, bars=bars,
            source_label=f"tiingo:{run_id}:sha256:{sha256(prices).hexdigest()}",
        )
        manifest.update({"status": "imported", "batch_id": result["batch_id"]})
        return {**result, "exchange": exchange, "ticker": ticker, "archive": str(archive)}
    except Exception:
        manifest["status"] = "failed"
        raise
    finally:
        # Never store exception messages, request headers, connection settings, or tokens.
        (archive / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
