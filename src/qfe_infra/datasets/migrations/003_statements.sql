-- Immutable full-quarter USD versions. Historical availability is distinct from ingestion.
CREATE TABLE market_data.quarterly_statement (
    data_vendor_id bigint NOT NULL REFERENCES market_data.data_vendor(id),
    symbol_id bigint NOT NULL REFERENCES market_data.symbol(id),
    filing_id text NOT NULL,
    fiscal_year integer NOT NULL CHECK (fiscal_year BETWEEN 1 AND 9999),
    quarter integer NOT NULL CHECK (quarter BETWEEN 1 AND 4),
    period_end date NOT NULL,
    published_at timestamptz NOT NULL,
    available_at timestamptz NOT NULL,
    revenue double precision,
    net_income double precision,
    operating_cash_flow double precision,
    capex double precision CHECK (capex >= 0),
    assets double precision,
    liabilities double precision,
    equity double precision,
    ingested_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (data_vendor_id, symbol_id, fiscal_year, quarter, filing_id),
    UNIQUE (data_vendor_id, symbol_id, fiscal_year, quarter, published_at),
    CHECK (period_end <= (published_at AT TIME ZONE 'UTC')::date)
);
