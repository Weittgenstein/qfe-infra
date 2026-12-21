from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from qfe_infra.corporate.accounting import Account
from qfe_infra.corporate.filings import audit
from qfe_infra.corporate.panel import (
    FiscalYear, IssuerSource, disclosures, fiscal_weeks, forecast_panel,
)
from qfe_infra.corporate.refinancing import Draw, asset_cost, refinancing_apv


def source(root, symbol, cik, extra):
    year = fiscal_weeks(2023, date(2023, 12, 30), extra=extra)
    rows, receipts = [], {}
    for j, day in enumerate(year.ends):
        accession = f"{symbol}_{j}"
        filed = day+timedelta(days=5)
        rows.append(dict(fy=2023, fp=("Q1", "Q2", "Q3", "FY")[j], accn=accession,
                         form="10-Q" if j < 3 else "10-K", filed=str(filed), end=str(day),
                         start=str(year.start), val=(j+1)**2*10))
        receipts[accession] = f"{filed}T11:31Z"
    # Receipt of the first YTD statement is delayed past the next filing.
    receipts[symbol+"_0"] = f"{year.ends[1]+timedelta(days=9)}T01:02Z"
    data = {"NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": rows}}}
    raw = json.dumps(dict(cik=cik, facts={"us-gaap": data})).encode()
    path = root/symbol
    path.mkdir()
    meta = dict(provider="sec", params=dict(cik=str(cik)), ingested_at="2025-05-01T00:00Z",
                sha256=sha256(raw).hexdigest())
    (path/"manifest.json").write_text(json.dumps(meta))
    (path/"response.json").write_bytes(raw)
    return IssuerSource(symbol, cik, path, (year,), receipts)


def test_multiple_fiscal_clocks_and_unequal_week_placement(tmp_path):
    a, b = source(tmp_path, "AAA", 4001, 1), source(tmp_path, "BBB", 4002, 4)
    assert a.calendars[0].ends[0] - b.calendars[0].ends[0] == timedelta(days=7)
    records = disclosures([a, b], clock="receipts")
    assert [v.account.operating_cash_flow for v in records] == [10, 30, 50, 70]*2
    assert records[0].account.known_at == records[1].account.known_at == pd.Timestamp(a.receipts["AAA_0"])
    assert records[3].account.published_at == records[3].account.known_at
    checks = audit(records, "2025-01-01T00:00Z")["annual"]
    assert [r["residual"] for r in checks if r["field"] == "operating_cash_flow"] == [0, 0]
    with pytest.raises(ValueError, match="receipt map"):
        disclosures([replace(a, receipts={})], clock="receipts")
    with pytest.raises(ValueError, match="receipt map"):
        disclosures([a], clock="filing_day")
    with pytest.raises(ValueError, match="unique"):
        disclosures([a, replace(b, symbol=a.symbol)], clock="receipts")
    with pytest.raises(ValueError, match="CIK"):
        disclosures([replace(a, cik=10)], clock="receipts")
    with pytest.raises(ValueError, match="contiguous"):
        disclosures([replace(a, calendars=a.calendars*2)], clock="receipts")
    with pytest.raises(ValueError):
        fiscal_weeks(2023, date(2023, 1, 1), extra=True)
    with pytest.raises(ValueError):
        FiscalYear(2023, a.calendars[0].start, a.calendars[0].ends[::-1])


def filings(n=32):
    rows = []
    for j, end in enumerate(pd.date_range("2013-03-31", periods=n, freq=pd.offsets.QuarterEnd())):
        for k, symbol in enumerate(("A", "B"), 1):
            stamp = end.tz_localize("UTC")+pd.Timedelta(days=14)
            rows.append(Account(symbol, f"{symbol}{j}", end.year, end.quarter, end.date(), stamp, stamp,
                                operating_cash_flow=k*(20+j+j%4), capex=k*(10+j//3),
                                current_assets=70+j, cash=10, current_liabilities=35, short_debt=3,
                                assets=100+j))
    return rows


def run(rows, **kwargs):
    pytest.importorskip("sklearn")
    return forecast_panel(rows, as_of="2025-02-01T00:00Z", issuers=("A", "B"),
                          min_train=8, draws=99, **kwargs)


def test_pricing_cutoffs_and_independent_pooled_refit():
    rows = filings()
    meta, tables = run(rows[::-1])
    json.dumps(meta, allow_nan=False)
    issued = tables["issued"]
    assert all(r.latest_label <= r.as_of for r in issued.itertuples() if pd.notna(r.latest_label))
    sub = issued[(issued.horizon == 1) & (issued.field == "operating_cash_flow")]
    chosen = sub.iloc[-2]
    train = sub[sub.quarter < chosen.quarter]
    amounts = {(r.symbol, r.ordinal): r.operating_cash_flow for r in rows}
    y = np.array([(amounts[r.symbol, r.quarter] - r.seasonal)/r.scale for r in train.itertuples()])
    x = np.stack(train.x)
    z = (x-x.mean(axis=0))/x.std(axis=0)
    beta = np.linalg.solve(z.T@z+8*np.eye(3), z.T@(y-y.mean()))
    pred = y.mean()+(chosen.x-x.mean(axis=0))/x.std(axis=0)@beta
    assert chosen.pooled == pytest.approx(chosen.seasonal+chosen.scale*pred)
    assert chosen.n_train == len(train)
    assert chosen.radius >= 0
    for item in meta["scores"]:
        if item["symbol"] is None:
            assert item["matched"] + sum(item["exclusions"].values()) == len(rows)
            assert len(item["paired_interval"]) == 2
    a = issued.query("field == 'operating_working_capital' and horizon == 1").iloc[0]
    assert a.seasonal == 70+1-10-(35-3)
    assert a.seasonal_filing == "A1"


def test_amendments_update_new_features_never_old_first_scores():
    rows = filings()
    _, before = run(rows)
    stamp = rows[32].known_at + pd.Timedelta(days=1)
    amended = replace(rows[32], filing_id="late", published_at=stamp, available_at=stamp,
                      operating_cash_flow=789)
    _, after = run([*rows, amended])
    old, new = before["issued"], after["issued"]
    early = old.as_of < stamp.isoformat()
    pd.testing.assert_frame_equal(old[early], new[early])
    scored = after["outcomes"]
    assert "late" not in set(scored.label)
    assert "late" in new.lag_filing.to_list()
    rows[32] = replace(rows[32], operating_cash_flow=None)
    _, missing = run([*rows, amended])
    assert "missing_first_value" in missing["excluded"].reason.to_list()
    assert "late" not in set(missing["outcomes"].label)
    delayed = replace(rows[10], available_at=rows[15].known_at)
    _, result = run([*rows[:10], delayed, *rows[11:]])
    assert "stale_origin" in result["excluded"].reason.to_list()


def test_debt_parity_usable_shield_and_issuer_calls():
    design = dict(fcff=[4., 4., 4.], ebit=[1., -1., 5.], draws=[Draw(0, 2, 100.), Draw(2, 3, 60., .01)],
                  debt_forwards=[.04]*3, asset_rate=.08, tax_rate=.25, next_nopat=6., ronic=.12, growth=.02)
    report, rows = refinancing_apv(**design)
    np.testing.assert_allclose(rows.tax_shield, [0, .25, 0, .6])
    np.testing.assert_allclose(rows.outstanding, [100, 100, 60, 0])
    assert report["largest_equity_call"] == pytest.approx(57.8)
    shield = .25/1.04+.6/1.04**3
    flows = sum(4/1.08**t for t in (1, 2, 3))
    terminal = 6*(1-.02/.12)/.06/1.08**3
    assert report["equity"] == pytest.approx(flows+terminal+shield-.6/1.04**2-100)
    with pytest.raises(ValueError, match="mature"):
        refinancing_apv(**dict(design, draws=[Draw(1, 4, 30)]))
    with pytest.raises(ValueError, match="Reverse"):
        refinancing_apv(**dict(design, ronic=.08), target_equity=20.)
    with pytest.raises(ValueError, match="No implied"):
        refinancing_apv(**design, target_equity=-1e6)


def test_curve_roll_repricing_and_terminal_precision():
    pytest.importorskip("scipy")
    design = dict(fcff=[5., 5., 6.], ebit=[1., 2., 3.], draws=[Draw(0, 1, 100.), Draw(1, 3, 80., .02)],
                  debt_forwards=[.04, .055, .06], asset_rate=.08, tax_rate=.25,
                  next_nopat=6., ronic=.12, growth=.0799999)
    report, table = refinancing_apv(**design)
    assert (table.lender @ table.discount) == pytest.approx(0., abs=1e-11)
    rate, growth, ronic = map(Decimal, (.08, .0799999, .12))
    manual = 6*(1-growth/ronic)/(rate-growth)/(1+rate)**3
    assert report["terminal_pv"] == pytest.approx(float(manual), rel=1e-13)
    base, _ = refinancing_apv(**dict(design, growth=.02))
    result, _ = refinancing_apv(**dict(design, growth=.01), target_equity=base["equity"])
    assert result["implied_growth"] == pytest.approx(.02)
    with pytest.raises(ValueError, match="growth"):
        refinancing_apv(**dict(design, growth=.08))


def test_proxy_beta_excludes_later_months_and_rejects_interior_gap():
    pytest.importorskip("linearmodels")
    pytest.importorskip("arch")
    market = np.random.default_rng(77).normal(0, .1, 40)
    idx = pd.date_range("2020-01-31", periods=len(market), freq=pd.offsets.MonthEnd(), tz="UTC")
    data = pd.DataFrame(dict(asset_excess=2*market+np.sin(np.arange(40))*.01,
                             market_excess=market, known=idx+pd.Timedelta(days=5)), idx)
    args = dict(annual_cash=.02, annual_market_premium=.05, as_of=idx[-1])
    result = asset_cost(data, **args)
    assert result["n"] == 39
    assert result["annual_rate"] == pytest.approx(.02+.05*np.polyfit(market[:-1],data.asset_excess[:-1],1)[0])
    data.iloc[-1, 0] = 20.
    assert result == asset_cost(data, **args)
    data.iloc[5, 2] = idx[-1]+pd.Timedelta(days=2)
    with pytest.raises(ValueError, match="consecutive"):
        asset_cost(data, **args)
