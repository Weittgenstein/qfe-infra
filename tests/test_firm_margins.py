from dataclasses import replace
from datetime import date
from hashlib import sha256
import json

import pandas as pd
import pytest

from qfe_infra.datasets.providers.sec import fiscal_year
from qfe_infra.economics.firms import firm_margins
from qfe_infra.universe import MarketPanel


def archive(root, wrong=False):
    start = date(2023, 1, 1)
    ends = [q.end_time.date() for q in pd.period_range("2023Q1", periods=4, freq="Q")]
    facts = {}
    for name, totals in {"Revenues": [100, 300, 400, 500], "GrossProfit": [40, 70, 130, 180],
                         "CostOfGoodsAndServicesSold": [60, 230, 270, 320 + int(wrong)]}.items():
        values = []
        for i, amount in enumerate(totals):
            if name == "GrossProfit" and i == 0:
                continue
            values.append(dict(fy=2023, fp=["Q1", "Q2", "Q3", "FY"][i], start=str(start),
                               accn=str(i), val=amount, end=str(ends[i]),
                               filed=str(ends[i] + pd.Timedelta(days=2)),
                               form="10-K" if i == 3 else "10-Q"))
        facts[name] = dict(units=dict(USD=values))
    raw = json.dumps(dict(cik=1, facts={"us-gaap": facts})).encode()
    (root / "response.json").write_bytes(raw)
    (root / "manifest.json").write_text(json.dumps(dict(provider="sec", sha256=sha256(raw).hexdigest())))
    return root, "AAPL", 2023, start, ends


def test_reconcile_gross_profit_and_keep_statement_schema(tmp_path):
    args = archive(tmp_path)
    rows, trace = fiscal_year(*args, include_margins=True)
    assert [r["gross_profit"] for r in trace] == [40, 30, 60, 50]
    original, plain = fiscal_year(*args)
    assert rows == original and "gross_profit" not in plain[-1]
    with pytest.raises(ValueError, match="Gross profit"):
        fiscal_year(*archive(tmp_path, wrong=True), include_margins=True)


def test_margin_weights_amendments_and_staleness(make_config, tmp_path):
    config = make_config(opens=range(100, 111))
    panel = MarketPanel.from_csv(config.csv_dir, config.symbol_list)
    days = panel.sessions
    rows, trace = fiscal_year(*archive(tmp_path), include_margins=True)
    prior = replace(rows[-1], fiscal_year=2022, filing_id="prior", period_end=date(2022, 12, 31),
                    published_at="2023-01-10T00:00Z", available_at="2023-01-10T00:00Z")
    rows.append(prior)
    trace.append(dict(trace[3], fiscal_year=2022, accession="prior", end=str(prior.period_end),
                      gross_profit=35.))
    initial = firm_margins(panel, rows, trace, as_of=days[6], max_age_days=9)
    rows.append(replace(rows[1], filing_id="new", published_at=days[4], available_at=days[6]))
    trace.append(dict(trace[1], accession="new", gross_profit=40.))
    result = firm_margins(panel, rows, trace, as_of=days[-1], max_age_days=9)
    pd.testing.assert_frame_equal(initial, result.loc[:days[6]])
    daily = result.xs("AAPL", level="symbol")
    assert pd.isna(daily.gross_margin_ttm.iloc[2])  # UTC date of availability
    assert daily.gross_margin.iloc[3] == .5
    assert daily.change_yoy.iloc[3] == pytest.approx(.15)
    assert daily.gross_margin_ttm.iloc[6] == .36
    assert daily.gross_margin_ttm.iloc[7] == .38
    assert daily.filing_lag_2.iloc[7] == "new"
    assert pd.isna(daily.gross_margin.iloc[-1])
    trace[-1]["gross_profit"] = None
    assert pd.isna(firm_margins(panel, rows, trace, as_of=days[7]).gross_margin_ttm.iloc[-1])
    with pytest.raises(ValueError, match="Mismatched"):
        firm_margins(panel, rows, trace[:-1], as_of=days[7])
