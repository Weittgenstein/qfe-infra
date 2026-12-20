"""Sequential gap repair. Database rows are the checkpoint across runs."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from .calendar import expected_sessions
from .models import identifier
from .providers.tiingo import StopBatch, TiingoError
from .tiingo_pipeline import ingest_tiingo


def missing_ranges(sessions, present):
    """Group adjacent missing exchange sessions, including across weekends."""
    first = None
    for day in sessions:
        if day not in present:
            if first is None:
                first = day
            last = day
        elif first is not None:
            yield first, last
            first = None
    if first is not None:
        yield first, last


def plan_update(store, *, exchange, tickers, start, end=None):
    tickers = tuple(identifier(t) for t in tickers)
    if not tickers or len(tickers) != len(set(tickers)):
        raise ValueError("Provide unique tickers")
    today = datetime.now(ZoneInfo("America/New_York")).date()
    end = end if end is not None else today - timedelta(days=1)
    if end >= today:
        raise ValueError("End must precede the current New York date")
    sessions = sorted(expected_sessions(exchange, start, end))
    jobs = []
    unexpected = {}
    for ticker in tickers:
        rows = store.query(vendor="TIINGO", exchange=exchange, tickers=[ticker], start=start,
                           end=end, allow_empty=True, include_actions=True)[ticker]
        present = {r[0] for r in rows}
        extra = present.difference(sessions)
        if extra:
            unexpected[ticker] = sorted(extra)
        for left, right in missing_ranges(sessions, present):
            jobs.append(dict(ticker=ticker, start=left, end=right, status="pending"))
    return dict(exchange=exchange, tickers=tickers, start=start, end=end, jobs=jobs,
                unexpected=unexpected, minimum_requests=2 * len(jobs))


def run_update(plan, client, *, archive_root="market_data/raw/tiingo", store):
    """Record progress after each range. Never serialize driver exceptions or credentials."""
    if plan["jobs"] and client is None:
        raise ValueError("A Tiingo client is required for missing sessions")
    run = {**plan, "jobs": [job.copy() for job in plan["jobs"]], "status": "running"}
    root = Path(archive_root).resolve() / "updates"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{uuid4().hex}.json"
    run["report"] = str(path)
    run["started_at"] = datetime.now(timezone.utc).isoformat()

    def checkpoint():
        run["updated_at"] = datetime.now(timezone.utc).isoformat()
        run["requests_sent"] = client.requests_sent if client else 0
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(run, default=str, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)

    checkpoint()
    for job in run["jobs"]:
        if client.max_requests is not None and client.max_requests - client.requests_sent < 2:
            job.update(status="stopped", reason="Insufficient budget for metadata and prices")
            run["status"] = "stopped"
            break
        job["status"] = "running"
        checkpoint()
        ticker, start, end = job["ticker"], job["start"], job["end"]
        try:
            result = ingest_tiingo(client, store, ticker=ticker, start=start, end=end,
                                   expected_exchange=run["exchange"], archive_root=archive_root)
            job.update(batch_id=result["batch_id"], archive=result["archive"],
                       inserted=result["inserted"])
            rows = store.query(vendor="TIINGO", exchange=run["exchange"], tickers=[ticker],
                               start=start, end=end, allow_empty=True, include_actions=True)[ticker]
            expected = expected_sessions(run["exchange"], start, end)
            actual = {r[0] for r in rows}
            job.update(missing=sorted(expected - actual), unexpected=sorted(actual - expected))
            job["status"] = "complete" if expected == actual else "incomplete"
        except StopBatch as exc:
            job.update(status="stopped", reason=str(exc))
            run["status"] = "stopped"
            break
        except TiingoError as exc:
            job.update(status="failed", reason=str(exc))
        except ValueError:
            job.update(status="failed", reason="Data validation or historical conflict")
        except Exception as exc:
            # A broken database or archive path should not consume further quota.
            job.update(status="failed", reason=type(exc).__name__)
            run["status"] = "stopped"
            break
        checkpoint()
    else:
        complete = not run["unexpected"] and all(j["status"] == "complete" for j in run["jobs"])
        run["status"] = "complete" if complete else "incomplete"
    checkpoint()
    return run
