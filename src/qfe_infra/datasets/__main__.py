"""Offline data CLI, separate from python -m qfe_infra."""

import argparse
from dataclasses import replace
from datetime import date
from getpass import getpass
import json
import os

from .calendar import US_EXCHANGES
from .quality import session_report
from .config import DatabaseConfig
from .export import export_snapshot
from .migrate import migrate
from .models import DailyBar
from .store import MarketStore


def demo_bars():
    # Synthetic dates and prices: deliberately not a validated US exchange calendar.
    values = [
        ("2024-01-02", 100, 102, 99, 101, 10000),
        ("2024-01-03", 103, 105, 102, 104, 12000),
        ("2024-01-04", 104, 107, 103, 106, 11000),
        ("2024-01-05", 107, 110, 106, 109, 15000),
        ("2024-01-08", 108, 109, 104, 105, 14000),
        ("2024-01-09", 104, 105, 100, 101, 13000),
        ("2024-01-10", 100, 102, 98, 99, 16000),
        ("2024-01-11", 100, 104, 99, 103, 13000),
        ("2024-01-12", 104, 108, 103, 107, 14500),
        ("2024-01-15", 108, 112, 107, 111, 17000),
    ]
    return [DailyBar(date.fromisoformat(row[0]), *row[1:]) for row in values]


def main():
    parser = argparse.ArgumentParser(description="PostgreSQL raw daily-data tools")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Read connection identity only")
    commands.add_parser("migrate", help="Apply versioned schema migrations")
    commands.add_parser("seed-demo", help="Insert synthetic DEMO data (safe to repeat)")
    tiingo = commands.add_parser("fetch-tiingo", help="Download and import one US ticker; store reported corporate actions")
    tiingo.add_argument("--symbol", required=True)
    tiingo.add_argument("--start", type=date.fromisoformat, required=True)
    tiingo.add_argument("--end", type=date.fromisoformat, required=True)
    tiingo.add_argument("--archive-dir", default="market_data/raw/tiingo")
    update = commands.add_parser("update-tiingo", help="Fill missing sessions for a US stock list")
    update.add_argument("--exchange", choices=US_EXCHANGES, required=True)
    update.add_argument("--symbols", "--tickers", nargs="+", required=True)
    update.add_argument("--start", type=date.fromisoformat, required=True)
    update.add_argument("--end", type=date.fromisoformat, help="Default: yesterday in New York")
    update.add_argument("--archive-dir", default="market_data/raw/tiingo")
    update.add_argument("--dry-run", action="store_true", help="Plan from database without API calls")
    update.add_argument("--min-interval", type=float, default=1, help="Seconds between HTTP starts")
    update.add_argument("--max-requests", type=int, help="HTTP budget including retries")
    export = commands.add_parser("export", help="Export a new CSV snapshot")
    validate = commands.add_parser("validate", help="Check daily sessions against the XNYS calendar")
    actions = commands.add_parser("actions", help="List reported dividends and splits")
    for command in (export, validate, actions):
        command.add_argument("--vendor", required=True)
        command.add_argument("--exchange", required=True,
                             choices=US_EXCHANGES if command is validate else None)
        command.add_argument("--symbols", "--tickers", nargs="+", required=True)
        command.add_argument("--start", type=date.fromisoformat, required=True)
        command.add_argument("--end", type=date.fromisoformat, required=True)
    export.add_argument("--include-actions", action="store_true",
                        help="Export daily dividends and splits in snapshot format 2")
    export.add_argument("--validate", action="store_true", help="Include session report in manifest")
    export.add_argument("--output-dir", default="market_data/snapshots")
    load = commands.add_parser("import-statements", help="Append normalized USD quarters")
    dump = commands.add_parser("export-statements", help="Export historical statement versions")
    for command in (load, dump):
        command.add_argument("--vendor", required=True)
        command.add_argument("--exchange", required=True)
        command.add_argument("--csv", required=True)
    dump.add_argument("--symbols", nargs="+", required=True)
    dump.add_argument("--as-of", help="Inclusive timezone-aware availability timestamp")
    args = parser.parse_args()
    try:
        config = DatabaseConfig.from_env()
        if config.password is None:
            config = replace(config, password=getpass("Database password: "))
        if args.command == "check":
            with config.connect() as conn:
                print(conn.execute(
                    "SELECT current_database(),current_user,inet_server_port(),current_setting('TimeZone')"
                ).fetchone())
        elif args.command == "migrate":
            print(json.dumps({"applied": migrate(config)}))
        elif args.command in ("import-statements", "export-statements"):
            from ..fundamentals import read_statements, write_statements
            from ..fundamentals.store import StatementStore
            store = StatementStore(config)
            if args.command == "import-statements":
                print(json.dumps(store.ingest(read_statements(args.csv), vendor=args.vendor,
                                              exchange=args.exchange)))
            else:
                rows = store.query(vendor=args.vendor, exchange=args.exchange,
                                   symbols=args.symbols, as_of=args.as_of)
                write_statements(rows, args.csv)
                print(json.dumps({"rows": len(rows)}))
        elif args.command == "seed-demo":
            print(json.dumps(MarketStore(config).ingest(
                vendor="SYNTHETIC", exchange="SYNTH", ticker="DEMO",
                bars=demo_bars(), source_label="built-in DEMO v1",
            )))
        elif args.command == "update-tiingo":
            from .providers.tiingo import TiingoClient
            from .update import plan_update, run_update
            store = MarketStore(config)
            plan = plan_update(store, exchange=args.exchange, tickers=args.symbols,
                               start=args.start, end=args.end)
            if args.dry_run:
                print(json.dumps(plan, default=str, indent=2))
                return
            client = None
            if plan["jobs"]:
                token = os.getenv("TIINGO_API_TOKEN") or getpass("Tiingo API token: ")
                client = TiingoClient(token, min_interval=args.min_interval,
                                      max_requests=args.max_requests)
            run = run_update(plan, client, store=store, archive_root=args.archive_dir)
            print(json.dumps(run, default=str, indent=2))
            if run["status"] != "complete":
                parser.exit(1 if run["status"] == "stopped" else 3)
        elif args.command == "fetch-tiingo":
            from .providers.tiingo import TiingoClient
            from .tiingo_pipeline import ingest_tiingo
            token = os.getenv("TIINGO_API_TOKEN") or getpass("Tiingo API token: ")
            # Verify the database connection before spending provider requests.
            with config.connect() as conn:
                if not conn.execute("SELECT to_regclass('market_data.corporate_action')").fetchone()[0]:
                    raise RuntimeError("Run datasets migrate before downloading")
            print(json.dumps(ingest_tiingo(
                TiingoClient(token), MarketStore(config), ticker=args.symbol,
                start=args.start, end=args.end, archive_root=args.archive_dir,
            )))
        elif args.command in ("validate", "actions"):
            rows = MarketStore(config).query(
                vendor=args.vendor, exchange=args.exchange, tickers=args.symbols,
                start=args.start, end=args.end, allow_empty=args.command == "validate", include_actions=True,
            )
            if args.command == "actions":
                print(json.dumps({
                    ticker: [{"date": r[0].isoformat(), "divCash": str(r[-2]),
                              "splitFactor": str(r[-1]), "batch_id": str(r[6])}
                             for r in bars if r[-2] is not None]
                    for ticker, bars in rows.items()
                }, indent=2))
                return
            report = session_report(rows, exchange=args.exchange, start=args.start, end=args.end)
            print(json.dumps({"vendor": args.vendor, **report}, indent=2))
            if report["status"] == "WARNING":
                parser.exit(3)
        else:
            print(export_snapshot(
                MarketStore(config), args.output_dir, vendor=args.vendor, exchange=args.exchange,
                tickers=args.symbols, start=args.start, end=args.end, validate=args.validate,
                include_actions=args.include_actions,
            ))
    except (ValueError, RuntimeError) as exc:
        # Application errors contain no connection credentials.
        parser.exit(1, f"Data command failed: {exc}\n")
    except Exception as exc:
        # Driver exceptions may contain connection details; never print them or a traceback.
        parser.exit(1, f"Data command failed ({type(exc).__name__}). "
                    "Check connection settings, migrations, and file permissions.\n")


if __name__ == "__main__":
    main()
