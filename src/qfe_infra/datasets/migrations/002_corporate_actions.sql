-- One reported event day per raw bar. The linked price owns batch provenance.
CREATE TABLE market_data.corporate_action (
    data_vendor_id bigint NOT NULL,
    symbol_id bigint NOT NULL,
    price_date date NOT NULL,
    div_cash numeric NOT NULL CHECK (div_cash >= 0 AND div_cash < 1e20 AND scale(div_cash) <= 12),
    split_factor numeric NOT NULL CHECK (split_factor > 0 AND split_factor < 1e20 AND scale(split_factor) <= 12),
    PRIMARY KEY (data_vendor_id, symbol_id, price_date),
    FOREIGN KEY (data_vendor_id, symbol_id, price_date)
        REFERENCES market_data.daily_price(data_vendor_id, symbol_id, price_date),
    CHECK (div_cash <> 0 OR split_factor <> 1)
);
