"""Fiscal calendars, receipt-time pooling and paired issuer forecast errors."""
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import groupby
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

from ..datasets.models import identifier, instant
from ..datasets.providers.public import read_archive
from ..fundamentals.statements import fingerprint, validated
from .accounting import _visible_filings
from .analysis import _classify
from .filings import _normalize


@dataclass(frozen=True)
class FiscalYear:
    year: int
    start: date
    ends: tuple[date, date, date, date]

    def __post_init__(self):
        if (type(self.year) is not int or not 1 <= self.year <= 9999 or
                not isinstance(self.ends, tuple) or len(self.ends) != 4 or
                any(type(x) is not date for x in (self.start, *self.ends)) or
                any(a >= b for a, b in zip((self.start, *self.ends), self.ends))):
            raise ValueError("Expected a fiscal year with four increasing quarter ends")


def fiscal_weeks(year, end, *, extra=None):
    """52 weeks, or 53 weeks with one specified 14-week quarter."""
    if (type(end) is not date or extra is not None and
            (type(extra) is not int or extra not in range(1, 5))):
        raise ValueError("Expected a date and optional extra-week quarter")
    start = end + timedelta(days=1, weeks=-52-int(extra is not None))
    ends = tuple(start + timedelta(weeks=13*q+int(extra is not None and q >= extra), days=-1)
                 for q in range(1, 5))
    return FiscalYear(year, start, ends)


@dataclass(frozen=True)
class IssuerSource:
    symbol: str
    cik: int
    path: Path
    calendars: tuple[FiscalYear, ...]
    receipts: Mapping | None = None


def disclosures(sources, *, clock):
    """Import one immutable Company Facts archive per CIK with an explicit clock policy."""
    if clock not in ("receipts", "filing_day", "local"):
        raise ValueError("Unknown SEC clock")
    symbols, ciks, rows = set(), set(), []
    for source in sources:
        symbol = identifier(source.symbol)
        if (type(source.cik) is not int or source.cik <= 0 or symbol in symbols or source.cik in ciks
                or not source.calendars):
            raise ValueError("Expected a unique issuer, CIK and at least one fiscal calendar")
        symbols.add(symbol)
        ciks.add(source.cik)
        if ((clock == "receipts") != (source.receipts is not None)
                or clock == "receipts" and not isinstance(source.receipts, Mapping)):
            raise ValueError("Provide an accession receipt map only for the receipts clock")
        meta, payload = read_archive(source.path, "sec")
        if int(payload["cik"]) != source.cik:
            raise ValueError("Wrong issuer CIK")
        previous = None
        for period in source.calendars:
            if previous and (period.year != previous.year+1 or
                             period.start != previous.ends[-1]+timedelta(days=1)):
                raise ValueError("Expected consecutive and contiguous fiscal years")
            try:
                rows.extend(_normalize(meta, payload, symbol, period.year, period.start, period.ends,
                                       source.receipts, clock == "local"))
            except KeyError as exc:
                if clock == "receipts" and exc.args[0] not in source.receipts:
                    raise ValueError("Incomplete Company Facts archive or accession receipt map") from exc
                raise
            previous = period
    validated(d.account for d in rows)
    if not rows:
        raise ValueError("No matching quarterly filings")
    return rows


_TARGETS = ("operating_cash_flow", "capex", "operating_working_capital")


def _measure(row, target):
    if row is None:
        return None
    if target == _TARGETS[-1]:
        return _classify(row, 0.)[target]
    return getattr(row, target)


def _predict(training, x, seasonal, scale, penalty):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), Ridge(alpha=penalty, solver="svd"))
    model.fit([r["x"] for r in training], [r["change"] for r in training])
    point = seasonal + scale * float(model.predict([x])[0])
    if not np.isfinite(point):
        raise ValueError("Nonfinite forecast")
    return point


def _score(rows, block, draws, seed):
    if not rows:
        return dict(matched=0)
    # Use actual calendar quarters for the bootstrap and retain empty
    # quarters. A 53-week year can move an end across a month boundary.
    dates = np.array([r["calendar_quarter"] for r in rows])
    dates -= dates.min()
    n = int(dates.max())+1
    baseline, model = [np.array([r[m] for r in rows]) for m in ("abs_seasonal", "abs_pooled")]
    covered = [r["covered"] for r in rows if r["covered"] is not None]
    result = dict(matched=len(rows), span=n, seasonal_mae=float(baseline.mean()),
                  pooled_mae=float(model.mean()), change=float((model-baseline).mean()),
                  intervals=len(covered), coverage=float(np.mean(covered)) if covered else None,
                  paired_interval=None, nonempty=0)
    if n < 2*block or len(set(dates)) < 2*block:
        return result
    loss = np.bincount(dates, weights=model-baseline)
    counts = np.bincount(dates)
    starts = np.random.default_rng(seed).integers(n, size=(draws, ceil(n/block)))
    sampled = (starts[:, :, None]+np.arange(block)).reshape(draws, -1)[:, :n] % n
    total = counts[sampled].sum(axis=1)
    estimates = loss[sampled].sum(axis=1)[total > 0]/total[total > 0]
    result["nonempty"] = len(estimates)
    if len(estimates) >= 2:
        result["paired_interval"] = np.quantile(estimates, [.025, .975]).tolist()
    return result


def forecast_panel(accounts, *, as_of, issuers, min_train=12, penalty=8., block=4, draws=999, seed=4701):
    """Seasonal and pooled forecasts. The caller declares comparable nonfinancial issuers."""
    if (type(min_train) is not int or min_train < 2 or type(block) is not int or block < 1
            or type(draws) is not int or draws < 2 or type(seed) is not int or seed < 0
            or isinstance(penalty, bool) or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Invalid training or inference design")
    if isinstance(issuers, str):
        raise ValueError("Expected a collection of comparable issuers")
    names = tuple(identifier(symbol) for symbol in issuers)
    if not names or len(set(names)) != len(names):
        raise ValueError("Expected distinct issuer labels")
    cutoff = instant(as_of)
    rows = [s for s in _visible_filings(accounts, cutoff) if s.symbol in names]
    if not rows:
        raise ValueError("Empty visible panel")
    rows.sort(key=lambda s: s.known_at)
    training, pending, latest, histories = defaultdict(list), {}, {}, defaultdict(list)
    issued, scores, excluded = [], [], []
    for stamp, batch in groupby(rows, key=lambda r: r.known_at):
        origins = []
        for row in batch:
            sym, q = row.symbol, row.ordinal
            key = (sym, q)
            if key not in latest:
                origins.append(key)
                for target in _TARGETS:
                    for h in (1, 4):
                        forecast = pending.pop((sym, q, target, h), None)
                        if forecast is None:
                            continue
                        actual = _measure(row, target)
                        if actual is None or instant(forecast["as_of"]).date() >= row.period_end:
                            reason = "missing_first_value" if actual is None else "late_origin"
                            excluded.append(dict(symbol=sym, quarter=q, field=target, horizon=h, reason=reason))
                            continue
                        scale = forecast["scale"]
                        change = (actual-forecast["seasonal"])/scale
                        training[target, h].append(dict(x=forecast["x"], change=change, stamp=stamp))
                        if forecast["pooled"] is None:
                            excluded.append(dict(symbol=sym, quarter=q, field=target, horizon=h, reason="warmup"))
                            continue
                        err = abs(actual-forecast["pooled"])/scale
                        histories[sym, target, h].append(err)
                        end = row.period_end
                        scores.append(dict(symbol=sym, field=target, horizon=h, quarter=q, actual=actual,
                                           label=row.filing_id, known_at=stamp.isoformat(),
                                           calendar_quarter=end.year*4+(end.month-1)//3,
                                           abs_pooled=err, abs_seasonal=abs(change),
                                           covered=None if forecast["radius"] is None else err <= forecast["radius"]))
            if key not in latest or latest[key].published_at < row.published_at:
                latest[key] = row
        # All labels in a release batch mature before any new origin.
        for sym, q in origins:
            origin = latest[sym, q]
            stale = q < max(k for s, k in latest if s == sym)
            for target in _TARGETS:
                now = _measure(origin, target)
                lag = _measure(latest.get((sym, q-4)), target)
                for h in (1, 4):
                    key = dict(symbol=sym, field=target, horizon=h, quarter=q+h)
                    base = _measure(latest.get((sym, q+h-4)), target)
                    scale = origin.assets
                    if stale or None in (now, lag, base, scale) or scale <= 0:
                        reason = "stale_origin" if stale else "missing_history_or_assets"
                        excluded.append(dict(key, reason=reason))
                        continue
                    x = [base/scale, now/scale, (now-lag)/scale]
                    if not np.isfinite(x).all():
                        raise ValueError("Nonfinite asset-scaled predictor")
                    data = training[target, h]
                    point = radius = None
                    if len(data) >= min_train:
                        point = _predict(data, x, base, scale, penalty)
                        if target == "capex":
                            point = max(0., point)
                        errors = sorted(histories[sym, target, h])
                        rank = ceil(.8*(len(errors)+1))
                        if rank <= len(errors):
                            radius = errors[rank-1]
                    issue = dict(key, filing=origin.filing_id, lag_filing=latest[sym, q-4].filing_id,
                                 seasonal_filing=latest[sym, q+h-4].filing_id,
                                 as_of=stamp.isoformat(), x=x, scale=scale,
                                 seasonal=base, pooled=point, radius=radius, n_train=len(data),
                                 latest_label=data[-1]["stamp"].isoformat() if data else None)
                    issued.append(issue)
                    pending[sym, q+h, target, h] = issue

    for sym, q, field, h in pending:
        excluded.append(dict(symbol=sym, field=field, horizon=h, quarter=q, reason="unreleased"))
    summary = []
    for field in _TARGETS:
        for h in (1, 4):
            for name in (*names, None):
                def selected(items):
                    return [r for r in items if (r["field"] == field and r["horizon"] == h
                                                 and (name is None or r["symbol"] == name))]
                summary.append(dict(symbol=name, field=field, horizon=h,
                                    exclusions=dict(Counter(r["reason"] for r in selected(excluded))),
                                    **_score(selected(scores), block, draws, seed)))
    meta = dict(as_of=cutoff.isoformat(), issuers=names, min_train=min_train, penalty=penalty,
                block=block, draws=draws, seed=seed, input_sha256=fingerprint(rows), scores=summary)
    return meta, dict(issued=pd.DataFrame(issued), outcomes=pd.DataFrame(scores), excluded=pd.DataFrame(excluded))
