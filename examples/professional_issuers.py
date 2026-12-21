"""Reproduce the offline issuer comparison and a synthetic refinancing scenario."""
import argparse
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from qfe_infra._reports import save_tables
from qfe_infra.corporate.filings import ISSUERS, archive_paths, audit, calendar
from qfe_infra.corporate.forecast import study
from qfe_infra.corporate.panel import FiscalYear, IssuerSource, disclosures, fiscal_weeks, forecast_panel
from qfe_infra.corporate.refinancing import Draw, asset_cost, refinancing_apv


def us_sources(root="market_data", *, first=2010, last=2025):
    """The five-issuer sample used for the Phase 47 comparison."""
    if not 2010 <= first <= last <= 2025:
        raise ValueError("The archived study defines FY2010 through FY2025")
    paths = archive_paths(root)
    sources = []
    for symbol, cik in ISSUERS.items():
        years = []
        for year in range(first, last+1):
            start, ends = calendar(symbol, year)
            if symbol == "AAPL":
                days = (ends[-1]-calendar(symbol, year-1)[1][-1]).days
                years.append(fiscal_weeks(year, ends[-1], extra=1 if days == 371 else None))
            else:
                years.append(FiscalYear(year, start, tuple(ends)))
        sources.append(IssuerSource(symbol, cik, paths[symbol], tuple(years)))
    return sources


def historical(root, cutoff):
    records = disclosures(us_sources(root), clock="filing_day")
    rows = [item.account for item in records]
    meta, tables = forecast_panel(rows, as_of=cutoff, issuers=("AAPL", "AMZN", "MSFT", "XOM"))
    ledger = audit(records, cutoff)
    benchmark = study(rows, cutoff)
    meta.update(kind="Company Facts", archives={r.account.symbol: r.source["archive"] for r in records},
                receipts={r.account.symbol: r.source["ingested_at"] for r in records},
                clock="filing_day", operating_cash_fraction=0.,
                annual_status=dict(Counter(r["status"] for r in ledger["annual"])),
                annual_checks=len(ledger["annual"]), coverage=ledger["coverage"],
                phase31_counts={str(h): sum(r["first"]["seasonal"]["n"] for r in benchmark["scores"]
                                            if r["horizon"] == h) for h in (1, 4)})
    tables["annual"] = pd.DataFrame(ledger["annual"])
    return meta, tables


def financing():
    rng = np.random.default_rng(4702)
    months = pd.date_range("2015-01-31", periods=120, freq=pd.offsets.MonthEnd(), tz="UTC")
    f = rng.normal(.005, .04, len(months))
    panel = pd.DataFrame(dict(market_excess=f, asset_excess=1.1*f+rng.normal(0., .02, len(f)),
                              known=months+pd.Timedelta(days=10)), index=months)
    discount = asset_cost(panel, as_of="2025-01-31T00:00Z", annual_cash=.03, annual_market_premium=.05)
    design = dict(fcff=[50., 62., 61., 76., 84.], ebit=[1., 85., 96., 107., 124.],
                  debt_forwards=[.04, .042, .05, .052, .046], tax_rate=.25,
                  asset_rate=discount["annual_rate"], next_nopat=96., ronic=.15, growth=.03)
    opening = Draw(0, 2, 180., .005)
    rollover = Draw(2, 5, 120., .01)
    a, base = refinancing_apv(**design, draws=[opening])
    b, roll = refinancing_apv(**design, draws=[opening, rollover], target_equity=a["equity"])
    return dict(kind="synthetic", beta=discount, no_roll=a, rollover=b), dict(no_roll=base, rollover=roll)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--as-of", default="2026-12-16T00:00Z")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/professional_issuers"))
    args = parser.parse_args()
    meta, tables = historical(args.archive, args.as_of) if args.archive else financing()
    meta["versions"] = {p: version(p) for p in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn")}
    print((save_tables(args.output_dir, meta, tables)/"summary.json").resolve())


if __name__ == "__main__":
    main()
