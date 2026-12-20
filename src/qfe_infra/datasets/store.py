"""Transactional ingestion and explicitly scoped daily-bar queries."""

from hashlib import sha256
import json
from uuid import uuid4
from zoneinfo import ZoneInfo

from .migrate import LOCK_ID
from .models import identifier, session_date, validate_bars


class MarketStore:
    def __init__(self, config):
        self.config = config

    def ingest(self, *, vendor, exchange, ticker, bars, source_label,
               timezone_name="America/New_York", currency="USD"):
        for code in (vendor, exchange, ticker):
            identifier(code)
        ZoneInfo(timezone_name)
        if currency != "USD":
            raise ValueError("Only USD equities are supported")
        if not isinstance(source_label, str) or not source_label or len(source_label) > 200:
            raise ValueError("Provide a short nonsecret source label")
        rows = validate_bars(bars)
        # Preserve the original digest format for batches without events.
        payload = [[str(v) for v in row.values()] for row in rows]
        events = [[str(b.price_date), str(b.div_cash), str(b.split_factor)]
                  for b in rows if b.has_action]
        if events:
            payload = {"bars": payload, "actions": events}
        canonical = json.dumps(payload, separators=(",", ":"))
        digest = sha256(canonical.encode()).hexdigest()
        batch_id = uuid4()
        with self.config.connect() as conn, conn.transaction():
            # Simple first-version serialization: safe duplicate/correction checks.
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
            conn.execute(
                "INSERT INTO market_data.exchange(code, timezone_name) VALUES (%s,%s) "
                "ON CONFLICT(code) DO NOTHING", (exchange, timezone_name),
            )
            exchange_id, stored_zone = conn.execute(
                "SELECT id, timezone_name FROM market_data.exchange WHERE code=%s", (exchange,)
            ).fetchone()
            if stored_zone != timezone_name:
                raise ValueError("Exchange timezone conflicts with existing metadata")
            conn.execute(
                "INSERT INTO market_data.data_vendor(code) VALUES (%s) ON CONFLICT(code) DO NOTHING",
                (vendor,),
            )
            vendor_id = conn.execute(
                "SELECT id FROM market_data.data_vendor WHERE code=%s", (vendor,)
            ).fetchone()[0]
            conn.execute(
                "INSERT INTO market_data.symbol(exchange_id,ticker,currency) VALUES (%s,%s,%s) "
                "ON CONFLICT(exchange_id,ticker) DO NOTHING", (exchange_id, ticker, currency),
            )
            symbol_id, stored_currency = conn.execute(
                "SELECT id,currency FROM market_data.symbol WHERE exchange_id=%s AND ticker=%s",
                (exchange_id, ticker),
            ).fetchone()
            if stored_currency != currency:
                raise ValueError("Symbol currency conflicts with existing metadata")
            existing = {r[0]: r[1:] for r in conn.execute(
                "SELECT price_date,open_price,high_price,low_price,close_price,volume, "
                "COALESCE(a.div_cash,0),COALESCE(a.split_factor,1) "
                "FROM market_data.daily_price LEFT JOIN market_data.corporate_action a "
                "USING (data_vendor_id,symbol_id,price_date) WHERE data_vendor_id=%s AND symbol_id=%s "
                "AND price_date BETWEEN %s AND %s",
                (vendor_id, symbol_id, rows[0].price_date, rows[-1].price_date),
            ).fetchall()}
            new_rows = []
            for bar in rows:
                if bar.price_date in existing:
                    if existing[bar.price_date][:5] != bar.values()[1:]:
                        raise ValueError("Historical price conflict; entire batch rejected")
                    if existing[bar.price_date][5:] != (bar.div_cash, bar.split_factor):
                        raise ValueError("Historical corporate action conflict; entire batch rejected")
                else:
                    new_rows.append(bar)
            conn.execute(
                "INSERT INTO market_data.ingestion_batch "
                "(id,data_vendor_id,symbol_id,source_label,content_sha256,price_basis,row_count,inserted_count) "
                "VALUES (%s,%s,%s,%s,%s,'raw',%s,%s)",
                (batch_id, vendor_id, symbol_id, source_label, digest, len(rows), len(new_rows)),
            )
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO market_data.daily_price "
                    "(data_vendor_id,symbol_id,price_date,open_price,high_price,low_price,close_price,volume,batch_id) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    [(vendor_id, symbol_id, *bar.values(), batch_id) for bar in new_rows],
                )
                new_actions = [(vendor_id, symbol_id, b.price_date, b.div_cash, b.split_factor)
                               for b in new_rows if b.has_action]
                if new_actions:
                    cur.executemany(
                        "INSERT INTO market_data.corporate_action "
                        "(data_vendor_id,symbol_id,price_date,div_cash,split_factor) "
                        "VALUES (%s,%s,%s,%s,%s)", new_actions,
                    )
        return {"action_days": len(events), "inserted_action_days": len(new_actions),
                "batch_id": str(batch_id), "rows": len(rows), "inserted": len(new_rows),
                "unchanged": len(rows) - len(new_rows), "content_sha256": digest}

    def query(self, *, vendor, exchange, tickers, start, end, allow_empty=False, include_actions=False):
        """Reject event-bearing raw prices unless the caller requests event fields."""
        tickers = tuple(tickers)
        if not tickers or len(set(tickers)) != len(tickers):
            raise ValueError("Provide unique tickers")
        for code in (vendor, exchange, *tickers):
            identifier(code)
        session_date(start)
        session_date(end)
        if start > end:
            raise ValueError("Start date must not exceed end date")
        with self.config.connect() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            records = conn.execute(
                "SELECT s.ticker,p.price_date,p.open_price,p.high_price,p.low_price,p.close_price,"
                "p.volume,p.batch_id,e.timezone_name,s.currency, "
                "a.div_cash,a.split_factor "
                "FROM market_data.daily_price p "
                "LEFT JOIN market_data.corporate_action a USING (data_vendor_id,symbol_id,price_date) "
                "JOIN market_data.symbol s ON s.id=p.symbol_id "
                "JOIN market_data.exchange e ON e.id=s.exchange_id "
                "JOIN market_data.data_vendor v ON v.id=p.data_vendor_id "
                "WHERE v.code=%s AND e.code=%s AND s.ticker=ANY(%s) "
                "AND p.price_date BETWEEN %s AND %s ORDER BY s.ticker,p.price_date",
                (vendor, exchange, list(tickers), start, end),
            ).fetchall()
        result = {ticker: [] for ticker in tickers}
        for row in records:
            if not include_actions and row[-2] is not None:
                raise ValueError(f"Corporate action for {row[0]} on {row[1]}; "
                                 "raw replay requires corporate-action accounting")
            result[row[0]].append(row[1:] if include_actions else row[1:-2])
        if not allow_empty and any(not rows for rows in result.values()):
            raise ValueError("At least one requested ticker has no rows in the selected range")
        return result
