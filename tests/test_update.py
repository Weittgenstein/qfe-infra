from datetime import date
from io import BytesIO
import json
from urllib.error import HTTPError

import pytest

from qfe_infra.datasets.providers.tiingo import TiingoClient
from qfe_infra.datasets.update import plan_update, run_update

START, END = date(2024, 1, 5), date(2024, 1, 10)
TOKEN = "test-token-private"


class Store:
    def __init__(self):
        self.days = {}

    def query(self, *, vendor, exchange, tickers, start, end, allow_empty, include_actions):
        assert vendor == "TIINGO" and exchange == "XNAS" and allow_empty and include_actions
        ticker, = tickers
        return {ticker: [(d,) for d in self.days.get(ticker, set()) if start <= d <= end]}

    def ingest(self, *, ticker, bars, **kwargs):
        self.days.setdefault(ticker, set()).update(b.price_date for b in bars)
        return dict(inserted=len(bars), batch_id="test")


def plan(store, tickers=("AAA", "BBB")):
    return plan_update(store, exchange="XNAS", start=START, end=END, tickers=tickers)


class Responses:
    def __init__(self, *responses):
        self.responses = iter(responses)

    def open(self, request, timeout):
        data = next(self.responses)
        if isinstance(data, int):
            raise HTTPError("url", data, TOKEN, {}, BytesIO(TOKEN.encode()))
        return BytesIO(json.dumps(data).encode())


def meta(ticker, exchange="NASDAQ"):
    return dict(ticker=ticker, exchangeCode=exchange)


def prices(*days):
    return [dict(date=f"2024-01-{day:02d}", open=10, close=10, low=9, high=11, volume=50,
                 divCash=0, splitFactor=1) for day in days]


def test_gaps_weekend_tail_and_duplicates():
    store = Store()
    store.days["AAA"] = {date(2024, 1, 9)}
    jobs = plan(store)["jobs"]
    assert [(j["ticker"], j["start"], j["end"]) for j in jobs] == [
        ("AAA", START, date(2024, 1, 8)), ("AAA", END, END), ("BBB", START, END)]
    with pytest.raises(ValueError, match="unique"):
        plan(store, ("AAA", "AAA"))
    with pytest.raises(ValueError, match="New York"):
        plan_update(store, exchange="XNAS", tickers=["AAA"], start=START, end=date.max)


def test_partial_then_resume_only_missing(tmp_path):
    store = Store()
    client = TiingoClient(TOKEN, _opener=Responses(meta("AAA"), prices(5, 9, 10),
                                                  meta("BBB"), prices(5, 8, 9, 10)))
    run = run_update(plan(store), client, store=store, archive_root=tmp_path)
    assert run["status"] == "incomplete"
    assert run["jobs"][0]["missing"] == [date(2024, 1, 8)]
    remaining = plan(store)
    assert remaining["minimum_requests"] == 2
    job, = remaining["jobs"]
    assert job["ticker"] == "AAA" and job["start"] == job["end"] == date(2024, 1, 8)
    retry = TiingoClient(TOKEN, _opener=Responses(meta("AAA"), prices(8)))
    assert run_update(remaining, retry, store=store, archive_root=tmp_path)["status"] == "complete"
    assert not plan(store)["jobs"]
    assert len(list((tmp_path / "updates").glob("*.json"))) == 2


@pytest.mark.parametrize("code", [401, 403, 429])
def test_stop_on_account_errors(code, tmp_path):
    store = Store()
    client = TiingoClient(TOKEN, _opener=Responses(code))
    run = run_update(plan(store), client, store=store, archive_root=tmp_path)
    assert run["status"] == "stopped" and run["requests_sent"] == 1
    assert [j["status"] for j in run["jobs"]] == ["stopped", "pending"]
    for path in tmp_path.rglob("*.json"):
        assert TOKEN not in path.read_text()


def test_budget_includes_retries_and_throttles(monkeypatch, tmp_path):
    store = Store()
    delays = []
    monkeypatch.setattr("qfe_infra.datasets.providers.tiingo.time.monotonic", lambda: 100)
    client = TiingoClient(TOKEN, _opener=Responses(503, meta("AAA")), _sleep=delays.append,
                          min_interval=2, max_requests=2)
    run = run_update(plan(store), client, store=store, archive_root=tmp_path)
    assert run["status"] == "stopped" and run["requests_sent"] == 2
    assert delays == [1, 2]
    assert not store.days


def test_exchange_mismatch_isolated(tmp_path):
    store = Store()
    client = TiingoClient(TOKEN, _opener=Responses(meta("AAA", "NYSE"), prices(5),
                                                  meta("BBB"), prices(5, 8, 9, 10)))
    run = run_update(plan(store), client, store=store, archive_root=tmp_path)
    assert [j["status"] for j in run["jobs"]] == ["failed", "complete"]
    assert set(store.days) == {"BBB"}


def test_storage_failure_stops_without_logging_details(tmp_path, monkeypatch):
    store = Store()
    def broken(**kwargs):
        raise OSError(TOKEN)
    monkeypatch.setattr(store, "ingest", broken)
    client = TiingoClient(TOKEN, _opener=Responses(meta("AAA"), prices(5)))
    run = run_update(plan(store), client, store=store, archive_root=tmp_path)
    assert run["status"] == "stopped" and run["jobs"][0]["reason"] == "OSError"
    assert TOKEN not in json.dumps(run, default=str)
