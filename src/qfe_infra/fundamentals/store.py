"""Transactional statement storage against existing exchange-specific securities."""

from ..datasets.migrate import LOCK_ID
from ..datasets.models import identifier
from .statements import Statement, _instant, fingerprint, validated


def _symbols(conn, exchange, symbols):
    for name in [exchange, *symbols]:
        identifier(name)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("Expected distinct symbols")
    result = dict(conn.execute("""
        SELECT s.ticker, s.id FROM market_data.symbol s
        JOIN market_data.exchange e ON e.id=s.exchange_id
        WHERE e.code=%s AND s.ticker=ANY(%s) AND s.currency='USD'
    """, (exchange, list(symbols))).fetchall())
    if len(result) != len(symbols):
        raise ValueError("Load price symbols for this exchange before statements")
    return result


def _query(conn, vendor, ids, cutoff=None):
    records = conn.execute("""
        SELECT s.ticker, q.filing_id, q.fiscal_year, q.quarter, q.period_end,
               q.published_at, q.available_at, q.revenue, q.net_income,
               q.operating_cash_flow, q.capex, q.assets, q.liabilities, q.equity
        FROM market_data.quarterly_statement q
        JOIN market_data.symbol s ON s.id=q.symbol_id
        JOIN market_data.data_vendor v ON v.id=q.data_vendor_id
        WHERE v.code=%s AND q.symbol_id=ANY(%s)
          AND (%s::timestamptz IS NULL OR greatest(q.published_at,q.available_at) <= %s)
    """, (vendor, list(ids.values()), cutoff, cutoff))
    return validated(Statement(*row) for row in records)


class StatementStore:
    def __init__(self, config):
        self.config = config

    def query(self, *, vendor, exchange, symbols, as_of=None):
        identifier(vendor)
        cutoff = None if as_of is None else _instant(as_of).to_pydatetime()
        with self.config.connect() as conn:
            return _query(conn, vendor, _symbols(conn, exchange, tuple(symbols)), cutoff)

    def ingest(self, rows, *, vendor, exchange):
        identifier(vendor)
        rows = validated(rows)
        with self.config.connect() as conn, conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (LOCK_ID,))
            ids = _symbols(conn, exchange, {r.symbol for r in rows})
            existing = _query(conn, vendor, ids)
            fresh = sorted(set(rows).difference(existing), key=lambda r: r.known_at)
            validated([*existing, *fresh])
            conn.execute("INSERT INTO market_data.data_vendor(code) VALUES (%s) ON CONFLICT DO NOTHING",
                         (vendor,))
            vendor_id = conn.execute("SELECT id FROM market_data.data_vendor WHERE code=%s",
                                     (vendor,)).fetchone()[0]
            with conn.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO market_data.quarterly_statement
                    (data_vendor_id,symbol_id,filing_id,fiscal_year,quarter,period_end,
                     published_at,available_at,revenue,net_income,operating_cash_flow,
                     capex,assets,liabilities,equity)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """, [(vendor_id, ids[r.symbol], r.filing_id, r.fiscal_year, r.quarter, r.period_end,
                       r.published_at.to_pydatetime(), r.available_at.to_pydatetime(), r.revenue,
                       r.net_income, r.operating_cash_flow, r.capex, r.assets, r.liabilities, r.equity)
                      for r in fresh])
        return dict(rows=len(rows), inserted=len(fresh), unchanged=len(rows)-len(fresh),
                    content_sha256=fingerprint(rows))
