"""Synthetic Tiingo payloads only: no token or licensed market-data fixtures."""

from datetime import date
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from urllib.error import HTTPError, URLError

import pytest

from qfe_infra import __version__
from quant_engine.datasets.providers.tiingo import TiingoClient, TiingoError, normalize, trading_date
from quant_engine.datasets.tiingo_pipeline import ingest_tiingo

START, END = date(2024, 1, 2), date(2024, 1, 3)
TOKEN = "synthetic-secret-token-not-valid"


def payload(**overrides):
    record = dict(date="2024-01-02T00:00:00.000Z", open=100, high=105, low=99,
                  close=101, volume=10000, adjOpen=50, adjHigh=52.5, adjLow=49.5,
                  adjClose=50.5, adjVolume=20000, divCash=0, splitFactor=1)
    record.update(overrides)
    return json.dumps([record]).encode()


META = b'{"ticker":"demo","exchangeCode":"NASDAQ","name":"Synthetic Example"}'


class Opener:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return BytesIO(response)


class Store:
    def __init__(self):
        self.calls = []

    def ingest(self, **kwargs):
        self.calls.append(kwargs)
        return {"batch_id": "synthetic-batch", "inserted": len(kwargs["bars"])}


def test_header_auth_and_raw_decimal_parsing():
    raw = payload().replace(b'"open": 100', b'"open": 100.123456789012')
    opener = Opener([raw])
    client = TiingoClient(TOKEN, _opener=opener)
    assert TOKEN not in repr(client)
    assert client.fetch("DEMO", start=START, end=END) == raw
    request, timeout = opener.requests[0]
    assert request.get_header("Authorization") == "Token " + TOKEN
    assert request.get_header("User-agent") == f"qfe-infra/{__version__}"
    assert TOKEN not in request.full_url and "startDate=2024-01-02" in request.full_url
    assert "resampleFreq=daily" in request.full_url and timeout == 20
    exchange, bars, actions = normalize(META, raw, ticker="DEMO", start=START, end=END)
    assert exchange == "XNAS" and not actions
    assert bars[0].open == Decimal("100.123456789012")
    assert bars[0].close == 101  # Not the adjusted close.


@pytest.mark.parametrize("status", [301, 401, 403, 404, 429])
def test_http_failure_no_retry_or_secret_leak(status):
    opener = Opener([HTTPError("https://example.invalid/" + TOKEN, status, TOKEN, {}, BytesIO(TOKEN.encode()))])
    with pytest.raises(TiingoError) as caught:
        TiingoClient(TOKEN, _opener=opener).fetch("DEMO")
    assert TOKEN not in str(caught.value)
    assert len(opener.requests) == 1


def test_bounded_retry():
    opener = Opener([URLError(TOKEN), HTTPError("url", 503, TOKEN, {}, None), META])
    delays = []
    assert TiingoClient(TOKEN, _opener=opener, _sleep=delays.append).fetch("DEMO") == META
    assert delays == [1, 2]
    opener = Opener([URLError(TOKEN)] * 3)
    with pytest.raises(TiingoError) as caught:
        TiingoClient(TOKEN, _opener=opener, _sleep=lambda _: None).fetch("DEMO")
    assert TOKEN not in str(caught.value) and len(opener.requests) == 3


def test_redirects_are_disabled():
    from quant_engine.datasets.providers.tiingo import NoRedirect
    assert NoRedirect().redirect_request(None, None, 302, "", {}, "https://evil.invalid") is None


def test_response_size_and_token_echo(monkeypatch):
    import quant_engine.datasets.providers.tiingo as module
    monkeypatch.setattr(module, "MAX_BYTES", 10)
    with pytest.raises(TiingoError, match="size"):
        TiingoClient(TOKEN, _opener=Opener([b"x" * 11])).fetch("DEMO")
    monkeypatch.setattr(module, "MAX_BYTES", 1000)
    with pytest.raises(TiingoError, match="authentication material"):
        TiingoClient(TOKEN, _opener=Opener([TOKEN.encode()])).fetch("DEMO")


@pytest.mark.parametrize("raw", [b"[]", b"{}", b"not json", b'[{"date":null}]',
                                payload(volume=1.5), payload(divCash=None),
                                payload(splitFactor=0), payload(high=90),
                                payload(date="2024-02-01"), payload(open=-1)])
def test_bad_payloads_fail(raw):
    with pytest.raises(TiingoError):
        normalize(META, raw, ticker="DEMO", start=START, end=END)


def test_duplicates_missing_actions_and_metadata():
    rows = json.loads(payload())
    with pytest.raises(TiingoError):
        normalize(META, json.dumps(rows * 2).encode(), ticker="DEMO", start=START, end=END)
    del rows[0]["divCash"]
    with pytest.raises(TiingoError):
        normalize(META, json.dumps(rows).encode(), ticker="DEMO", start=START, end=END)
    for meta in (b'{}', b'{"ticker":"DEMO","exchangeCode":"UNKNOWN"}'):
        with pytest.raises(TiingoError):
            normalize(meta, payload(), ticker="DEMO", start=START, end=END)


@pytest.mark.parametrize("stamp", ["2024-01-02T00:00:00-05:00", "2024-01-02T16:00:00Z", None])
def test_session_date_does_not_guess_timezone(stamp):
    with pytest.raises(TiingoError):
        trading_date(stamp)


def test_session_date_preserved():
    assert trading_date("2024-01-02T00:00:00.000Z") == START


def test_archive_success_and_no_overwrite(tmp_path):
    store = Store()
    paths = []
    for _ in range(2):
        raw = payload()
        client = TiingoClient(TOKEN, _opener=Opener([META, raw]))
        result = ingest_tiingo(client, store, ticker="DEMO", start=START, end=END, archive_root=tmp_path)
        from pathlib import Path
        archive = Path(result["archive"])
        paths.append(archive)
        assert (archive / "prices.json").read_bytes() == raw
        manifest = json.loads((archive / "manifest.json").read_text())
        assert manifest["status"] == "imported"
        assert manifest["files"]["prices.json"] == sha256(raw).hexdigest()
        assert TOKEN not in (archive / "manifest.json").read_text()
        assert sha256(raw).hexdigest() in store.calls[-1]["source_label"]
    assert paths[0] != paths[1] and len(store.calls) == 2


@pytest.mark.parametrize("changes", [dict(divCash=0.25), dict(splitFactor=2)])
def test_corporate_actions_archived_and_ingested(tmp_path, changes):
    store = Store()
    raw = payload(**changes)
    ingest_tiingo(TiingoClient(TOKEN, _opener=Opener([META, raw])), store,
                  ticker="DEMO", start=START, end=END, archive_root=tmp_path)
    bar, = store.calls[0]["bars"]
    assert bar.div_cash == Decimal(str(changes.get("divCash", 0)))
    assert bar.split_factor == Decimal(str(changes.get("splitFactor", 1)))
    folder = next(tmp_path.iterdir())
    assert (folder / "prices.json").read_bytes() == raw
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "imported" and manifest["corporate_actions"]


def test_network_error_manifest_sanitized(tmp_path):
    store = Store()
    client = TiingoClient(TOKEN, attempts=1, _opener=Opener([META, URLError(TOKEN)]))
    with pytest.raises(TiingoError):
        ingest_tiingo(client, store, ticker="DEMO", start=START, end=END, archive_root=tmp_path)
    manifest = next(tmp_path.glob("*/manifest.json")).read_text()
    assert TOKEN not in manifest and json.loads(manifest)["status"] == "failed"
    assert not store.calls


def test_today_and_invalid_range_do_not_download(tmp_path):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    client = TiingoClient(TOKEN, _opener=Opener([]))
    today = datetime.now(ZoneInfo("America/New_York")).date()
    with pytest.raises(ValueError):
        ingest_tiingo(client, Store(), ticker="DEMO", start=START, end=today, archive_root=tmp_path)
    with pytest.raises(ValueError):
        ingest_tiingo(client, Store(), ticker="DEMO", start=END, end=START, archive_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_database_conflict_keeps_archive(tmp_path):
    class ConflictingStore(Store):
        def ingest(self, **kwargs):
            raise ValueError("Historical price conflict")
    with pytest.raises(ValueError):
        ingest_tiingo(TiingoClient(TOKEN, _opener=Opener([META, payload()])),
                      ConflictingStore(), ticker="DEMO", start=START, end=END, archive_root=tmp_path)
    manifest = json.loads(next(tmp_path.glob("*/manifest.json")).read_text())
    assert manifest["status"] == "failed"
