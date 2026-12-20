"""Opt-in integration tests. Never point these at a research or course database."""

from dataclasses import replace
from datetime import date
import os
from uuid import uuid4

import pytest

from qfe_infra import Backtest, BacktestConfig
from qfe_infra.datasets import DatabaseConfig, MarketStore, DailyBar
from qfe_infra.datasets.__main__ import demo_bars
from qfe_infra.datasets.export import export_snapshot
from qfe_infra.datasets.migrate import migrate

pytestmark = pytest.mark.postgres


@pytest.fixture(scope="module")
def database():
    name = os.getenv("QUANT_TEST_DB_NAME")
    if not name:
        pytest.skip("Set QUANT_TEST_DB_NAME to an isolated quant_test_* database")
    if not name.startswith("quant_test_"):
        pytest.fail("Refusing a non-test database name")
    pytest.importorskip("psycopg")
    config = replace(DatabaseConfig.from_env(), dbname=name)
    migrate(config)
    return config


def ingest(store, ticker, bars=None, vendor="TEST"):
    return store.ingest(vendor=vendor, exchange="SYNTH", ticker=ticker,
                        bars=demo_bars() if bars is None else bars,
                        source_label="automated synthetic test")


def test_migrations_repeatable(database):
    assert migrate(database) == []


def test_migrations_ignore_checkout_line_endings(database, monkeypatch):
    import importlib
    from types import SimpleNamespace
    module = importlib.import_module("qfe_infra.datasets.migrate")
    originals = list(module.files("qfe_infra.datasets").joinpath("migrations").iterdir())
    resources = [
        SimpleNamespace(
            name=p.name,
            read_text=lambda encoding, p=p: p.read_text(encoding=encoding).replace("\n", "\r\n"),
        ) for p in originals if p.name.endswith(".sql")
    ]
    root = SimpleNamespace(joinpath=lambda name: SimpleNamespace(iterdir=lambda: iter(resources)))
    monkeypatch.setattr(module, "files", lambda name: root)
    assert migrate(database) == []


def test_database_roundtrip_duplicate_and_export(database, tmp_path):
    store = MarketStore(database)
    ticker = "T" + uuid4().hex[:12].upper()
    first = ingest(store, ticker)
    second = ingest(store, ticker)
    assert first["inserted"] == 10
    assert second["inserted"] == 0 and second["unchanged"] == 10
    assert first["batch_id"] != second["batch_id"]
    snapshot = export_snapshot(store, tmp_path, vendor="TEST", exchange="SYNTH",
                               tickers=[ticker], start=date(2024, 1, 2), end=date(2024, 1, 15))
    result = Backtest(BacktestConfig(snapshot, (ticker,))).simulate_trading()
    assert len(result.fills) == 1
    assert result.metrics["final_equity"] == pytest.approx(100798.7)


def test_conflict_rolls_back_batch(database):
    store = MarketStore(database)
    ticker = "T" + uuid4().hex[:12].upper()
    ingest(store, ticker)
    before = database_count(database)
    correction = DailyBar(date(2024, 1, 2), 101, 102, 99, 101, 10000)
    new_bar = DailyBar(date(2024, 1, 16), 100, 102, 99, 101, 10000)
    with pytest.raises(ValueError, match="conflict"):
        ingest(store, ticker, [new_bar, correction])
    assert database_count(database) == before
    with pytest.raises(ValueError, match="no rows"):
        store.query(vendor="TEST", exchange="SYNTH", tickers=[ticker],
                    start=date(2024, 1, 16), end=date(2024, 1, 16))


def database_count(config):
    with config.connect() as conn:
        return tuple(conn.execute("SELECT (SELECT count(*) FROM market_data.ingestion_batch), "
                                  "(SELECT count(*) FROM market_data.daily_price)").fetchone())


def test_vendor_isolation_date_filter_and_precision(database):
    store = MarketStore(database)
    ticker = "T" + uuid4().hex[:12].upper()
    ingest(store, ticker)
    precise = DailyBar(date(2024, 1, 2), "100.123456789012", 105, 99, 101, 12345)
    ingest(store, ticker, [precise], vendor="OTHER")
    found = store.query(vendor="OTHER", exchange="SYNTH", tickers=[ticker],
                        start=date(2024, 1, 2), end=date(2024, 1, 2))[ticker]
    assert len(found) == 1 and found[0][1] == precise.open
    assert found[0][5] == 12345
    with pytest.raises(ValueError):
        store.query(vendor="TEST", exchange="SYNTH", tickers=[ticker],
                    start=date(2024, 2, 1), end=date(2024, 1, 1))


def test_constraints_and_failed_metadata_rollback(database):
    import psycopg
    store = MarketStore(database)
    ticker = "T" + uuid4().hex[:12].upper()
    ingest(store, ticker)
    with database.connect() as conn:
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            with conn.transaction():
                conn.execute("INSERT INTO market_data.symbol(exchange_id,ticker,currency) "
                             "VALUES (-1,'NOEXCHANGE','USD')")
        with pytest.raises(psycopg.errors.UniqueViolation):
            with conn.transaction():
                conn.execute("INSERT INTO market_data.daily_price "
                             "(data_vendor_id,symbol_id,price_date,open_price,high_price,"
                             "low_price,close_price,volume,batch_id) "
                             "SELECT data_vendor_id,symbol_id,price_date,open_price,high_price,"
                             "low_price,close_price,volume,batch_id FROM market_data.daily_price LIMIT 1")
    with pytest.raises(ValueError, match="timezone"):
        store.ingest(vendor="TEST", exchange="SYNTH", ticker="UNUSED",
                     timezone_name="UTC", bars=demo_bars(), source_label="test")


def test_missing_symbol_does_not_create_snapshot(database, tmp_path):
    store = MarketStore(database)
    with pytest.raises(ValueError, match="no rows"):
        export_snapshot(store, tmp_path / "absent", vendor="TEST", exchange="SYNTH",
                        tickers=["MISSING"], start=date(2024, 1, 2), end=date(2024, 1, 15))
    assert not (tmp_path / "absent").exists()


def test_migration_checksum_guard(database):
    with database.connect() as conn:
        version, checksum = conn.execute(
            "SELECT version,checksum FROM market_data.schema_migrations ORDER BY version LIMIT 1"
        ).fetchone()
        try:
            conn.execute("UPDATE market_data.schema_migrations SET checksum='invalid' WHERE version=%s",
                         (version,))
            with pytest.raises(ValueError, match="checksum"):
                migrate(database)
        finally:
            conn.execute("UPDATE market_data.schema_migrations SET checksum=%s WHERE version=%s",
                         (checksum, version))


def test_server_side_failure_rolls_back_all_rows_and_metadata(database):
    import psycopg
    ticker = "T" + uuid4().hex[:12].upper()
    with database.connect() as conn:
        # A temporary test constraint forces the second row to fail after the first insert.
        conn.execute("ALTER TABLE market_data.daily_price ADD CONSTRAINT test_reject_volume "
                     "CHECK (volume <> 987654321) NOT VALID")
        before = database_count(database)
        try:
            bars = [
                DailyBar(date(2024, 2, 1), 100, 102, 99, 101, 100),
                DailyBar(date(2024, 2, 2), 100, 102, 99, 101, 987654321),
            ]
            with pytest.raises(psycopg.errors.CheckViolation):
                ingest(MarketStore(database), ticker, bars)
            assert database_count(database) == before
            assert conn.execute("SELECT count(*) FROM market_data.symbol WHERE ticker=%s",
                                (ticker,)).fetchone()[0] == 0
        finally:
            conn.execute("ALTER TABLE market_data.daily_price DROP CONSTRAINT test_reject_volume")


def test_tiingo_pipeline_to_database_and_backtest(database, tmp_path):
    import json
    from qfe_infra.datasets.tiingo_pipeline import ingest_tiingo
    ticker = "T" + uuid4().hex[:12].upper()
    records = [
        dict(date=b.price_date.isoformat() + "T00:00:00.000Z",
             open=int(b.open), high=int(b.high), low=int(b.low), close=int(b.close),
             volume=b.volume, divCash=0, splitFactor=1)
        for b in demo_bars()
    ]
    class SyntheticClient:
        def fetch(self, requested, **kwargs):
            assert requested == ticker
            return json.dumps(records if kwargs else
                              {"ticker": ticker, "exchangeCode": "NASDAQ"}).encode()
    store = MarketStore(database)
    options = dict(ticker=ticker, start=date(2024, 1, 2), end=date(2024, 1, 15),
                   archive_root=tmp_path / "raw")
    first = ingest_tiingo(SyntheticClient(), store, **options)
    second = ingest_tiingo(SyntheticClient(), store, **options)
    assert first["inserted"] == 10 and second["inserted"] == 0
    assert first["archive"] != second["archive"]
    with database.connect() as conn:
        label = conn.execute(
            "SELECT source_label FROM market_data.ingestion_batch WHERE id=%s",
            (first["batch_id"],),
        ).fetchone()[0]
        assert label.startswith("tiingo:") and ":sha256:" in label
    snapshot = export_snapshot(
        store, tmp_path / "snapshots", vendor="TIINGO", exchange="XNAS", tickers=[ticker],
        start=options["start"], end=options["end"],
    )
    result = Backtest(BacktestConfig(snapshot, (ticker,))).simulate_trading()
    assert result.metrics["final_equity"] == pytest.approx(100798.7)


def test_validate_cli_and_snapshot(database, monkeypatch, capsys, tmp_path):
    import json
    import sys
    from qfe_infra.datasets.__main__ import main

    ticker = "T" + uuid4().hex[:12].upper()
    store = MarketStore(database)
    store.ingest(vendor="TEST", exchange="XNAS", ticker=ticker,
                 bars=demo_bars(), source_label="calendar fixture")
    monkeypatch.setattr(DatabaseConfig, "from_env", lambda: database)
    monkeypatch.setattr("qfe_infra.datasets.__main__.getpass", lambda _: None)
    args = ["datasets", "validate", "--vendor", "TEST", "--exchange", "XNAS",
            "--start", "2024-01-02", "--end", "2024-01-12", "--tickers", ticker]
    monkeypatch.setattr(sys, "argv", args)
    main()
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"
    args[9] = "2024-01-16"
    args.append("ABSENT")
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 3
    report = json.loads(capsys.readouterr().out)
    assert report["symbols"]["ABSENT"]["actual"] == 0
    assert report["symbols"][ticker]["missing"] == ["2024-01-16"]
    assert report["symbols"][ticker]["unexpected"] == ["2024-01-15"]
    args.pop()
    args[1] = "export"
    args.extend(["--validate", "--output-dir", str(tmp_path)])
    main()
    manifest = json.loads(next(tmp_path.glob("snapshot-*/manifest.json")).read_text())
    assert manifest["calendar_validation"]["symbols"][ticker] == report["symbols"][ticker]


def test_tiingo_actions_roundtrip_and_export_guard(database, tmp_path, monkeypatch, capsys):
    import json
    from decimal import Decimal
    from qfe_infra.datasets.__main__ import main
    from qfe_infra.datasets.tiingo_pipeline import ingest_tiingo

    ticker = "T" + uuid4().hex[:12].upper()
    store = MarketStore(database)
    first, second = demo_bars()[:2]

    class Client:
        def fetch(self, symbol, **kwargs):
            if not kwargs:
                return json.dumps({"ticker": symbol, "exchangeCode": "NASDAQ"}).encode()
            return json.dumps([
                dict(date=b.price_date.isoformat(), open=int(b.open), high=int(b.high),
                     low=int(b.low), close=int(b.close), volume=b.volume,
                     divCash=0.123456789012 if b == second else 0,
                     splitFactor=0.25 if b == second else 1)
                for b in (second, first)
            ]).encode()

    dates = dict(start=first.price_date, end=second.price_date)
    options = dict(ticker=ticker, **dates, archive_root=tmp_path / "raw")
    original = ingest_tiingo(Client(), store, **options)
    repeat = ingest_tiingo(Client(), store, **options)
    assert original["action_days"] == original["inserted_action_days"] == 1
    assert repeat["inserted_action_days"] == repeat["inserted"] == 0
    assert original["content_sha256"] == repeat["content_sha256"]
    scope = dict(vendor="TIINGO", exchange="XNAS", tickers=[ticker], **dates)
    rows = store.query(**scope, include_actions=True)[ticker]
    assert rows[0][-2:] == (None, None)
    assert rows[1][-2:] == (Decimal("0.123456789012"), Decimal("0.25"))
    with pytest.raises(ValueError, match="Corporate action"):
        export_snapshot(store, tmp_path / "blocked", **scope, validate=True)
    assert not (tmp_path / "blocked").exists()
    export_snapshot(store, tmp_path / "clean", **{**scope, "end": first.price_date})

    monkeypatch.setattr(DatabaseConfig, "from_env", lambda: database)
    monkeypatch.setattr("qfe_infra.datasets.__main__.getpass", lambda _: None)
    args = ["datasets", "actions", "--vendor", "TIINGO", "--exchange", "XNAS",
            "--symbols", ticker, "--start", "2024-01-02", "--end", "2024-01-03"]
    monkeypatch.setattr("sys.argv", args)
    main()
    assert json.loads(capsys.readouterr().out)[ticker] == [
        dict(date="2024-01-03", divCash="0.123456789012", splitFactor="0.25",
             batch_id=original["batch_id"])
    ]
    args[1] = "validate"
    main()
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"


def test_action_revisions_reject_whole_batch(database):
    store = MarketStore(database)
    ticker = "T" + uuid4().hex[:12].upper()
    first, second, third = demo_bars()[:3]
    ingest(store, ticker, [first, replace(second, split_factor=2)])
    before = database_count(database)
    for change in (replace(first, div_cash=1), second, replace(second, split_factor=3)):
        with pytest.raises(ValueError, match="corporate action conflict"):
            ingest(store, ticker, [change, third])
        assert database_count(database) == before
    assert ingest(store, ticker, [second], vendor="OTHER")["inserted"] == 1


def test_snapshot_action_replay(database, tmp_path):
    import json
    from decimal import Decimal

    ticker = "T" + uuid4().hex[:12].upper()
    store = MarketStore(database)
    bars = [
        DailyBar(date(2024, 1, 2), 100, 100, 100, 100, 10),
        DailyBar(date(2024, 1, 3), 100, 100, 100, 100, 10),
        DailyBar(date(2024, 1, 4), 49, 49, 49, 49, 10, "2.000000000000", 2),
    ]
    store.ingest(vendor="TEST", exchange="XNAS", ticker=ticker, bars=bars,
                 source_label="synthetic split and dividend")
    path = export_snapshot(store, tmp_path, vendor="TEST", exchange="XNAS", tickers=[ticker],
                           start=bars[0].price_date, end=bars[-1].price_date,
                           validate=True, include_actions=True)
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["format_version"] == 2
    assert manifest["calendar_validation"]["status"] == "PASS"
    result = Backtest(BacktestConfig(path, (ticker,))).simulate_trading()
    assert result.corporate_actions.div_cash.iloc[0] == Decimal("2")
    assert result.positions[ticker].iloc[-1] == 200
    assert result.metrics["final_equity"] == pytest.approx(99998.70)


def test_update_cli_dry_run_budget_and_resume(database, tmp_path, monkeypatch, capsys):
    import json
    from io import BytesIO
    from urllib.parse import parse_qs, urlsplit

    from qfe_infra.datasets.__main__ import main
    from qfe_infra.datasets.providers import tiingo

    first, second = ["T" + uuid4().hex[:12].upper() for _ in range(2)]
    bars = demo_bars()[:4]
    store = MarketStore(database)
    store.ingest(vendor="TIINGO", exchange="XNAS", ticker=first, bars=[bars[0], bars[2]],
                 source_label="gapped history")
    calls = []

    class Opener:
        def open(self, request, timeout):
            url = urlsplit(request.full_url)
            ticker = url.path.split("/")[3]
            params = parse_qs(url.query)
            if not params:
                return BytesIO(json.dumps(dict(ticker=ticker, exchangeCode="NASDAQ")).encode())
            start, end = params["startDate"][0], params["endDate"][0]
            calls.append((ticker, start, end))
            data = [dict(date=b.price_date.isoformat(), open=int(b.open), close=int(b.close),
                         low=int(b.low), high=int(b.high), volume=b.volume,
                         divCash=0.5 if b == bars[1] else 0, splitFactor=1)
                    for b in bars if start <= b.price_date.isoformat() <= end]
            return BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(tiingo, "build_opener", lambda *args: Opener())
    monkeypatch.setattr(DatabaseConfig, "from_env", lambda: database)
    monkeypatch.delenv("TIINGO_API_TOKEN", raising=False)
    monkeypatch.setattr("qfe_infra.datasets.__main__.getpass",
                        lambda prompt: None if prompt.startswith("Database") else pytest.fail("token prompt"))
    args = ["datasets", "update-tiingo", "--exchange", "XNAS", "--symbols", first, second,
            "--start", "2024-01-02", "--end", "2024-01-05", "--archive-dir", str(tmp_path),
            "--min-interval", "0", "--max-requests", "4", "--dry-run"]
    monkeypatch.setattr("sys.argv", args)
    main()
    assert json.loads(capsys.readouterr().out)["minimum_requests"] == 6
    assert not calls and not list(tmp_path.iterdir())
    args.pop()
    monkeypatch.setenv("TIINGO_API_TOKEN", "synthetic-private-token")
    with pytest.raises(SystemExit) as caught:
        main()
    assert caught.value.code == 1
    stopped = json.loads(capsys.readouterr().out)
    assert stopped["status"] == "stopped" and stopped["requests_sent"] == 4
    assert calls == [(first, "2024-01-03", "2024-01-03"), (first, "2024-01-05", "2024-01-05")]
    main()
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["status"] == "complete" and resumed["requests_sent"] == 2
    assert calls[-1] == (second, "2024-01-02", "2024-01-05")
    monkeypatch.delenv("TIINGO_API_TOKEN")
    main()
    assert json.loads(capsys.readouterr().out)["jobs"] == []
    assert len(calls) == 3
    assert len(list((tmp_path / "updates").glob("*.json"))) == 3
    for ticker, rows in store.query(vendor="TIINGO", exchange="XNAS", tickers=[first, second],
                                    start=bars[0].price_date, end=bars[-1].price_date,
                                    include_actions=True).items():
        assert len(rows) == 4 and rows[1][-2] == 0.5


def test_statement_history_idempotency_conflicts_and_cutoff(database):
    from qfe_infra.fundamentals import Statement
    from qfe_infra.fundamentals.store import StatementStore

    symbol = "F" + uuid4().hex[:8].upper()
    ingest(MarketStore(database), symbol)
    store = StatementStore(database)
    opts = dict(exchange="SYNTH", vendor="REPORTS")
    row = Statement(symbol, "first", 2023, 4, date(2023, 12, 31), "2024-01-01T14:00Z",
                    "2024-01-02T03:00Z", net_income=4)
    revision = replace(row, filing_id="second", published_at="2024-01-08T13:00Z", net_income=6)
    assert store.ingest([row], **opts)["inserted"] == 1
    assert store.ingest([row], **opts)["unchanged"] == 1
    with pytest.raises(ValueError, match="Duplicate"):
        store.ingest([revision, replace(row, assets=9)], **opts)
    assert store.query(symbols=[symbol], **opts) == [row]
    assert store.ingest([row, revision], **opts)["inserted"] == 1
    assert store.query(symbols=[symbol], as_of="2024-01-02T02:59Z", **opts) == []
    assert store.query(symbols=[symbol], as_of=row.available_at, **opts) == [row]
    assert store.query(symbols=[symbol], **opts) == [row, revision]
    assert store.query(symbols=[symbol], exchange="SYNTH", vendor="OTHER") == []


def test_tiingo_verification_report(database, tmp_path):
    from examples.verify_tiingo import verify, archive_client
    report = verify(tmp_path, "synthetic")
    assert report["coverage"]["missing"] == ["2020-08-12"]
    assert report["event_count"] == 2 and report["max_equity_error"] < 1e-7
    assert report["conflict_rejected"] and report["idempotent"]
    path = tmp_path / report["archive"]
    (path / "prices.json").write_bytes(b"[]")
    with pytest.raises(ValueError, match="hash"):
        archive_client(path, "SYN105")
