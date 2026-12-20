-- PostgreSQL 16+. Raw daily prices only. All tables belong to this project schema.
CREATE TABLE market_data.exchange (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code text NOT NULL UNIQUE,
    timezone_name text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE market_data.data_vendor (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE market_data.symbol (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    exchange_id bigint NOT NULL REFERENCES market_data.exchange(id),
    ticker text NOT NULL,
    currency text NOT NULL CHECK (currency = 'USD'),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE(exchange_id, ticker)
);
CREATE TABLE market_data.ingestion_batch (
    id uuid PRIMARY KEY,
    data_vendor_id bigint NOT NULL REFERENCES market_data.data_vendor(id),
    symbol_id bigint NOT NULL REFERENCES market_data.symbol(id),
    source_label text NOT NULL,
    content_sha256 text NOT NULL,
    price_basis text NOT NULL CHECK (price_basis = 'raw'),
    row_count integer NOT NULL CHECK (row_count > 0),
    inserted_count integer NOT NULL CHECK (inserted_count BETWEEN 0 AND row_count),
    ingested_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE market_data.daily_price (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    data_vendor_id bigint NOT NULL REFERENCES market_data.data_vendor(id),
    symbol_id bigint NOT NULL REFERENCES market_data.symbol(id),
    price_date date NOT NULL,
    open_price numeric NOT NULL,
    high_price numeric NOT NULL,
    low_price numeric NOT NULL,
    close_price numeric NOT NULL,
    volume bigint NOT NULL CHECK (volume >= 0),
    batch_id uuid NOT NULL REFERENCES market_data.ingestion_batch(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE(data_vendor_id, symbol_id, price_date),
    CHECK (open_price > 0 AND open_price < 1e20 AND scale(open_price) <= 12),
    CHECK (high_price > 0 AND high_price < 1e20 AND scale(high_price) <= 12),
    CHECK (low_price > 0 AND low_price < 1e20 AND scale(low_price) <= 12),
    CHECK (close_price > 0 AND close_price < 1e20 AND scale(close_price) <= 12),
    CHECK (high_price >= open_price AND high_price >= close_price AND high_price >= low_price),
    CHECK (low_price <= open_price AND low_price <= close_price)
);
CREATE INDEX daily_price_symbol_date ON market_data.daily_price(symbol_id, price_date);
