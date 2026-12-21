"""Offline, accession-level normalization of a bounded US GAAP Company Facts sample."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import json
from pathlib import Path

from ..datasets.models import instant
from ..datasets.providers.public import read_archive
from ..datasets.providers.sec import QUARTERS, TAGS, filed_day
from ..fundamentals.statements import AMOUNTS, validated
from .accounting import Account, reconcile, snapshot


ISSUERS = {"AAPL": 320193, "MSFT": 789019, "AMZN": 1018724, "JPM": 19617, "XOM": 34088}
BALANCES = {
    **{k: TAGS[k] for k in ("assets", "liabilities", "equity")},
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "equipment": ("PropertyPlantAndEquipmentNet",),
    "retained_earnings": ("RetainedEarningsAccumulatedDeficit",),
    "current_assets": ("AssetsCurrent",), "current_liabilities": ("LiabilitiesCurrent",),
    "short_debt": ("DebtCurrent",), "long_debt": ("LongTermDebtNoncurrent",),
    "total_equity": ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",),
    "cash_total": ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",),
}
FLOWS = {
    **{k: TAGS[k] for k in AMOUNTS[:4]},
    "operating_income": ("OperatingIncomeLoss",), "depreciation": ("Depreciation",),
    "investing_cash_flow": ("NetCashProvidedByUsedInInvestingActivities",),
    "financing_cash_flow": ("NetCashProvidedByUsedInFinancingActivities",),
    "dividends": ("PaymentsOfDividends",), "dividends_declared": ("DividendsCommonStockCash",),
    "cash_change": ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
                    "PeriodIncreaseDecreaseIncludingExchangeRateEffect",),
    "currency_effect": ("EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",),
}
# A limited debt proxy for a nonfinancial issuer with both components disclosed.
COMPONENTS = {"current_maturities": ("LongTermDebtCurrent",), "paper": ("CommercialPaper",)}


def calendar(symbol, year):
    """Issuer calendars in the FY2020–24 study. Week 53 fell in Apple's FY2023 Q1."""
    if symbol == "AAPL":
        anchor = date(year, 9, 30)
        end = anchor - timedelta(days=(anchor.weekday() - 5) % 7)
        start = end + timedelta(days=1, weeks=-53 if year == 2023 else -52)
        return start, [end - timedelta(weeks=13*i) for i in (3, 2, 1, 0)]
    if symbol == "MSFT":
        return date(year-1, 7, 1), [date(year-1, 9, 30), date(year-1, 12, 31),
                                   date(year, 3, 31), date(year, 6, 30)]
    return date(year, 1, 1), [date(year, m, d) for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))]


@dataclass(frozen=True)
class Disclosure:
    account: Account
    source: dict
    fields: dict

    def record(self):
        return dict(account=self.account.record(), source=self.source, fields=self.fields)


def _group(payload, year, start, ends):
    """Discard comparative periods, other units and contexts outside the declared fiscal calendar."""
    if len(ends) != 4 or any(a >= b for a, b in zip([start, *ends], ends)):
        raise ValueError("Expected fiscal start and four increasing quarter ends")
    groups = defaultdict(lambda: defaultdict(list))
    gaap = payload["facts"]["us-gaap"]
    for name, tags in {**FLOWS, **BALANCES, **COMPONENTS}.items():
        for tag in tags:
            for row in gaap.get(tag, {}).get("units", {}).get("USD", []):
                q = QUARTERS.get(row.get("fp"))
                if not q or row.get("fy") != year or row["end"] != str(ends[q - 1]):
                    continue
                if row["form"] not in (("10-K", "10-K/A") if q == 4 else ("10-Q", "10-Q/A")):
                    continue
                if name not in FLOWS:
                    if "start" in row:
                        continue
                    kind = "instant"
                elif row.get("start") == str(start):
                    kind = "ytd"
                elif q > 1 and row.get("start") == str(ends[q-2] + timedelta(days=1)):
                    kind = "quarter"
                else:
                    continue
                x = row["val"]
                if type(x) is not int or abs(x) >= 2**53:
                    raise ValueError("Expected whole USD within the exact statement range")
                key = row["filed"], row["accn"], q, row["form"]
                groups[key][name].append(dict(tag=tag, kind=kind, start=row.get("start"),
                                              end=row["end"], frame=row.get("frame"), value=x))
    return groups


def _resolve(facts, q, prior):
    """A direct flow and an independently derived quarter must agree exactly."""
    direct = {f["value"] for f in facts if f["kind"] != "ytd" or q == 1}
    totals = {f["value"] for f in facts if f["kind"] == "ytd"}
    derived, used = set(), []
    if q > 1:
        for f in facts:
            if f["kind"] != "ytd":
                continue
            for old in prior:
                if old["kind"] == "ytd" and old["tag"] == f["tag"]:
                    derived.add(f["value"] - old["value"])
                    used.append(old)
    candidates = direct | derived
    if len(totals) > 1 or len(candidates) > 1:
        status = "conflict"
    elif direct:
        status = "checked" if derived else "reported"
    elif derived:
        status = "difference"
    else:
        status = "no_comparable_prior" if totals else "missing"
    item = dict(status=status, facts=facts)
    if used:
        item.update(prior=used, differences=sorted(derived))
    if len(totals) == 1:
        item["ytd"] = next(iter(totals))
    value = next(iter(candidates)) if len(candidates) == 1 and status != "conflict" else None
    return value, item


def fiscal_disclosures(path, symbol, year, start, ends, *, available=None, local=False):
    """Load one explicit issuer calendar. Availability overrides are accession timestamps."""
    meta, payload = read_archive(path, "sec")
    return _normalize(meta, payload, symbol, year, start, ends, available, local)


def _normalize(meta, payload, symbol, year, start, ends, available, local):
    cik = int(payload["cik"])
    if int(meta["params"]["cik"]) != cik or ISSUERS.get(symbol, cik) != cik:
        raise ValueError(f"Wrong issuer in SEC archive for {symbol}")
    if local and available is not None:
        raise ValueError("Choose one availability clock")
    ingested = instant(meta["ingested_at"])
    versions, prior, seen = [], {}, set()
    # Treat each filing day as a single publication batch. Resolve the
    # preceding fiscal quarter first, including a same-day amendment.
    # Accession strings convey identity only, never intraday precedence.
    groups = _group(payload, year, start, ends)
    for key in sorted(groups, key=lambda k: (k[0], k[2])):
        filed, accession, q, form = key
        group = groups[key]
        if accession in seen:
            raise ValueError("Inconsistent filing identity")
        seen.add(accession)
        published = instant(filed_day(filed))
        if q in prior and prior[q][0] == published:
            raise ValueError("Ambiguous same-day versions of a fiscal quarter")
        received = ingested if local else published if available is None else instant(available[accession])
        known = max(published, received)
        source = dict(cik=cik, accession=accession, form=form, filed=filed, unit="USD", taxonomy="us-gaap",
                      start=str(start), ends=list(map(str, ends)), archive=meta["sha256"],
                      ingested_at=ingested.isoformat(), available_at=received.isoformat())
        # Freeze the preceding YTD input at publication. Wait for both
        # receipts below. Never backfill from a later publication batch.
        previous = prior.get(q - 1)
        amounts, trace = {}, {}
        for field in {**BALANCES, **FLOWS, **COMPONENTS}:
            old = previous[3].get(field, []) if previous else []
            value, detail = _resolve(group.get(field, []), q, old)
            if "prior" in detail:
                detail.update(prior_accession=previous[1], prior_known_at=previous[2].isoformat())
                received = max(received, previous[2])
            if field in ("capex", "dividends", "dividends_declared", "depreciation") and value is not None and value < 0:
                detail.update(status="invalid_sign")
                value = None
            amounts[field], trace[field] = value, detail
        maturities, paper = (amounts.pop(k) for k in COMPONENTS)
        if trace["short_debt"]["status"] == "missing" and None not in (maturities, paper):
            amounts["short_debt"] = maturities + paper
            trace["short_debt"].update(status="proxy", components=list(COMPONENTS))
        account = Account(symbol, accession, year, q, ends[q - 1], published, received, **amounts)
        versions.append(Disclosure(account, source, trace))
        prior[q] = published, accession, known, group
    validated(d.account for d in versions)
    return versions


def archive_paths(root="market_data"):
    """Read five exact local request matches. Never acquire data or select by year-end completeness."""
    paths = {}
    for folder in ("105", "economic", "expansion/macro_sec"):
        for manifest in (Path(root) / folder).glob("*-*/manifest.json"):
            meta = json.loads(manifest.read_text())
            for symbol, cik in ISSUERS.items():
                if meta.get("provider") == "sec" and meta.get("params") == {"cik": str(cik)}:
                    if symbol in paths:
                        raise ValueError(f"Ambiguous archives for {symbol}")
                    paths[symbol] = manifest.parent
    missing = sorted(ISSUERS.keys() - paths.keys())
    if missing:
        raise ValueError(f"Missing SEC archives for {missing}")
    return paths


def collect(root="market_data"):
    """Read the five predeclared FY2020–24 histories."""
    paths = archive_paths(root)
    records = []
    for symbol in ISSUERS:
        meta, payload = read_archive(paths[symbol], "sec")
        for year in range(2020, 2025):
            records.extend(_normalize(meta, payload, symbol, year, *calendar(symbol, year), None, False))
    return records


def history(root="market_data"):
    """All quarterly account versions in the offline sample, including partial filings."""
    return validated(d.account for d in collect(root))


def audit(records, as_of):
    """Coverage, accounting checks and annual flow reconciliation for one vintage."""
    records = list(records)
    cutoff = instant(as_of)
    rows = snapshot((d.account for d in records), cutoff)
    by_id = {(d.account.symbol, d.account.filing_id): d for d in records if d.account.known_at <= cutoff}
    by_period = {(s.symbol, s.ordinal): s for s in rows}
    coverage, checks, annual = defaultdict(Counter), [], []
    for s in rows:
        previous = by_period.get((s.symbol, s.ordinal - 1))
        info = by_id[s.symbol, s.filing_id]
        counts = coverage[s.symbol]
        counts["quarters"] += 1
        for field in {**BALANCES, **FLOWS}:
            counts[field] += int(getattr(s, field) is not None)
        checks.append(dict(symbol=s.symbol, accession=s.filing_id, year=s.fiscal_year, quarter=s.quarter,
                           residuals=reconcile(s, previous),
                           exceptions={k: v["status"] for k, v in info.fields.items()
                                       if v["status"] in ("conflict", "invalid_sign", "no_comparable_prior")}))
        if s.quarter != 4:
            continue
        quarters = [by_period.get((s.symbol, s.ordinal - i)) for i in (3, 2, 1, 0)]
        for field in FLOWS:
            total = info.fields[field].get("ytd")
            values = [getattr(q, field, None) for q in quarters]
            residual, status = None, "incomplete"
            if total is not None and None not in values:
                same_tags = set.intersection(*(
                    {f["tag"] for f in by_id[q.symbol, q.filing_id].fields[field]["facts"]} for q in quarters))
                if same_tags:
                    residual = sum(int(v) for v in values) - total
                    status = "matched" if residual == 0 else "conflict"
                else:
                    status = "incomparable"
            annual.append(dict(symbol=s.symbol, year=s.fiscal_year, field=field, total=total,
                               accessions=[q.filing_id if q else None for q in quarters],
                               status=status, residual=residual))
    return dict(as_of=cutoff.isoformat(), coverage=dict(coverage), checks=checks, annual=annual)
