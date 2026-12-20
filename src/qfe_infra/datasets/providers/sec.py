"""Normalize US GAAP Company Facts for an explicit issuer fiscal calendar."""
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal

import pandas as pd

from ...fundamentals import Statement
from ...fundamentals.statements import validated
from ..history import Fact
from .public import read_archive

TAGS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"),
    "net_income": ("NetIncomeLoss",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "assets": ("Assets",), "liabilities": ("Liabilities",), "equity": ("StockholdersEquity",),
}
QUARTERS = {"Q1": 1, "Q2": 2, "Q3": 3, "FY": 4}


def filed_day(day):
    # No acceptance time in Company Facts. Block the entire US Eastern filing date.
    return pd.Timestamp(day, tz="America/New_York") + pd.DateOffset(days=1)


def shares(path, symbol):
    _, payload = read_archive(path, "sec")
    rows = payload["facts"].get("dei", {}).get("EntityCommonStockSharesOutstanding", {})
    for row in rows.get("units", {}).get("shares", []):
        if row["form"] in ("10-Q", "10-Q/A", "10-K", "10-K/A"):
            stamp = filed_day(row["filed"])
            yield Fact(symbol, "shares", row["val"], date.fromisoformat(row["end"]),
                       stamp, stamp, "SEC-DEI", row["accn"])


def fiscal_year(path, symbol, year, start, ends, *, available=None, include_margins=False):
    """Return Phase 9 statements and a trace. Dates are inclusive and issuer-specific."""
    meta, payload = read_archive(path, "sec")
    if len(ends) != 4 or any(a >= b for a, b in zip([start, *ends], ends)):
        raise ValueError("Expected fiscal start and four increasing quarter ends")
    grouped = defaultdict(dict)
    concepts = TAGS
    if include_margins:
        concepts = dict(TAGS, gross_profit=("GrossProfit",), cost_of_sales=("CostOfGoodsAndServicesSold",))
    for field, tags in concepts.items():
        for tag in tags:
            concept = payload["facts"]["us-gaap"].get(tag, {})
            for row in concept.get("units", {}).get("USD", []):
                q = QUARTERS.get(row.get("fp"))
                if not q or row.get("fy") != year or row["end"] != str(ends[q - 1]):
                    continue
                form = row["form"]
                if form not in (("10-K", "10-K/A") if q == 4 else ("10-Q", "10-Q/A")):
                    continue
                if field in ("assets", "liabilities", "equity"):
                    if "start" in row:
                        continue
                    kind = "instant"
                elif row.get("start") == str(start):
                    kind = "ytd"
                elif q > 1 and row.get("start") == str(ends[q - 2] + timedelta(days=1)):
                    kind = "quarter"
                else:
                    continue
                key = row["accn"], q, form, row["filed"]
                old = grouped[key].get((field, kind))
                amount = Decimal(str(row["val"]))
                if not amount.is_finite() or (old and old[0] != amount):
                    raise ValueError("Conflicting USD facts for one context")
                grouped[key][field, kind] = amount, tag

    versions, trace, quarters = [], [], {}
    for (accn, q, form, filed), facts in sorted(grouped.items(), key=lambda item: item[0][-1]):
        published = filed_day(filed)
        known = published if available is None else available[accn]
        # Derive residuals only from earlier versions already visible at this filing.
        prior = {}
        for s in versions:
            if s.known_at <= published and s.published_at < published:
                prior[s.quarter] = s
        amounts, totals = {}, {}
        for field in concepts:
            direct = facts.get((field, "quarter")) or facts.get((field, "instant"))
            value = direct[0] if direct else None
            if (field, "ytd") in facts:
                total = facts[field, "ytd"][0]
                totals[field] = str(total)
                parts = [quarters[prior[i].filing_id, i][field] if i in prior else None for i in range(1, q)]
                if None not in parts:
                    residual = total - sum(parts)
                    if value is not None and residual != value:
                        raise ValueError("Quarter does not reconcile with reported YTD")
                    value = residual
            amounts[field] = value
        quarters[accn, q] = amounts
        versions.append(Statement(symbol, accn, year, q, ends[q - 1], published, known,
                                  **{key: amounts[key] for key in TAGS}))
        trace.append(dict(cik=payload["cik"], accession=accn, form=form, filed=filed, unit="USD",
                          fiscal_year=year, quarter=q, end=str(ends[q - 1]), ytd=totals,
                          tags={f"{k}.{kind}": tag for (k, kind), (_, tag) in facts.items()},
                          prior=[s.filing_id for s in prior.values()], archive=meta["sha256"]))
        if include_margins:
            revenue, gross, cost = (amounts[k] for k in ("revenue", "gross_profit", "cost_of_sales"))
            if None not in (revenue, cost):
                if gross is not None and revenue - cost != gross:
                    raise ValueError("Gross profit does not reconcile with revenue and cost of sales")
                gross = amounts["gross_profit"] = revenue - cost
            trace[-1].update(symbol=symbol, revenue=versions[-1].revenue,
                             gross_profit=float(gross) if gross is not None else None,
                             cost_of_sales=float(cost) if cost is not None else None)
    if not versions:
        raise ValueError("No supported USD filings for supplied fiscal calendar")
    return validated(versions), trace
