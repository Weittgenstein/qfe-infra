"""Ex-post full spreads on the July 1, 2026 Daily TAQ sample. No trading inputs."""
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd


OPEN = pd.Timestamp("2026-07-01 09:30", tz="America/New_York").tz_convert("UTC")
CLOSE = OPEN + pd.Timedelta(hours=6, minutes=30)
METRICS = ["quoted_bp", "effective_bp", "realized_bp", "impact_bp"]


def _micro(values):
    """Exact decimal prices in microdollars. Keep integer headroom for twice-mid differences."""
    if not values.str.fullmatch(r"(?:[0-9]{1,8}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})").fillna(False).all():
        raise ValueError("Invalid price or finer than one microdollar")
    return np.fromiter((int(Decimal(x) * 1_000_000) for x in values), dtype=np.int64)


def _validate(table):
    key = pd.MultiIndex.from_arrays([table.Symbol, table.sip, table.Sequence_Number.astype("int64")])
    if (table.empty or not table.row.is_unique or not table.row.is_monotonic_increasing
            or not key.is_monotonic_increasing or not key.is_unique or table.Symbol.isna().any()):
        raise ValueError("Expected unique source rows sorted by symbol, SIP and sequence")
    day = OPEN.tz_convert("America/New_York").normalize()
    for stamp in (table.sip, table.participant):
        if (stamp.dt.tz is None or stamp.isna().any() or stamp.min() < day
                or stamp.max() >= day + pd.Timedelta(days=1)):
            raise ValueError("Expected timezone-aware July 1 sample")


def _cancellations(t):
    """After the session only. The original's 08 flag is not an observation at its SIP time."""
    codes = t.Trade_Correction_Indicator
    keys = ["Symbol", "Exchange", "Trade_Id"]
    original = t[codes == "08"].set_index(keys)
    cancel = t[codes == "10"].set_index(keys)
    if (not codes.isin(["00", "08", "10"]).all() or not original.index.is_unique
            or not cancel.index.is_unique or len(original) != len(cancel)
            or not original.sip.lt(cancel.sip.reindex(original.index)).all()):
        raise ValueError("Unsupported correction or unmatched cancellation")
    return len(cancel)


def _lookup(t, q, seconds):
    # Daily TAQ is grouped by symbol. Do not search backwards past an invalid NBBO.
    times = t.sip + pd.Timedelta(seconds=seconds)
    groups = q.groupby("Symbol", sort=False).indices
    result = np.full(len(t), -1, dtype=np.int64)
    for name, rows in t.groupby("Symbol", sort=False).indices.items():
        candidates = groups[name]
        indices = q.sip.iloc[candidates].searchsorted(times.iloc[rows], side="right" if seconds else "left")-1
        result[rows] = np.where(indices >= 0, candidates[indices], -1)
    return result


def _marks(t, q, seconds):
    pos = _lookup(t, q, seconds)
    mark = q.reindex(pos).reset_index(drop=True)
    age = t.sip + pd.Timedelta(seconds=seconds) - mark.sip
    mark["age"] = age
    mark["usable"] = mark.valid.eq(True) & mark.sip.ge(OPEN) & mark.sip.lt(CLOSE)
    return mark


def _score(t, pre, post, seconds, max_age):
    limit = pd.Timedelta(seconds=max_age)
    entry = 2*t.price - pre.twice_mid
    horizon = t.sip + pd.Timedelta(seconds=seconds)
    reasons = [
        ("correction", t.Trade_Correction_Indicator.ne("00")),
        ("outside", t.sip.lt(OPEN) | t.sip.ge(CLOSE) | t.participant.lt(OPEN)),
        ("trade_clock", t.participant.gt(t.sip)),
        ("sale_condition", ~t.regular),
        ("nonpositive", t.price.le(0) | t.volume.le(0)),
        ("bad_prior", ~pre.usable),
        ("stale_prior", pre.age.gt(limit)),
        ("midpoint", entry.eq(0)),
        ("close", horizon.ge(CLOSE)),
        ("bad_mark", ~post.usable),
        ("stale_mark", post.age.gt(limit)),
    ]
    reason = np.select([v.to_numpy(dtype=bool, na_value=True) for _, v in reasons],
                       [name for name, _ in reasons], default="included")
    audit = pd.DataFrame(dict(Symbol=t.Symbol, trade_row=t.row, time=t.sip, horizon=horizon,
                              prior_row=pre.row.astype("Int64"),
                              mark_row=post.row.astype("Int64").where(horizon.lt(CLOSE) & t.sip.ge(OPEN)),
                              reason=reason))
    use = reason == "included"
    sign = np.sign(entry[use]).astype("int64")
    start = pre.twice_mid[use].astype("int64")
    end = post.twice_mid[use].astype("int64")
    effective = sign * (2*t.price[use] - start)
    realized = sign * (2*t.price[use] - end)
    impact = sign * (end - start)
    if not (effective == realized + impact).all():
        raise ValueError("Full-spread identity failed")
    audit.loc[use, "sign"] = sign
    for field, value in zip(METRICS, [pre.width[use], effective, realized, impact], strict=True):
        audit.loc[use, field] = value * 20_000. / start
    return audit


def _summary(audit):
    use = audit[audit.reason == "included"]
    metrics = use[METRICS].mean().to_dict() if len(use) else None
    residual = (use.effective_bp - use.realized_bp - use.impact_bp).abs()
    return dict(rows=len(use), symbols=use.Symbol.nunique(), reasons=audit.reason.value_counts().to_dict(),
                trade_mean=metrics, max_abs_error_bp=float(residual.max()) if len(use) else None)


def study(trades, quotes, pairs=None):
    """Return per-specification diagnostics, by-symbol means and the primary row audit."""
    t, q = (f.reset_index(drop=True) for f in (trades, quotes))
    for frame in (t, q):
        _validate(frame)
    if set(t.Symbol) != set(q.Symbol):
        raise ValueError("Expected paired symbol groups")
    cancelled = _cancellations(t)
    t["price"] = _micro(t.Trade_Price)
    t["volume"] = pd.to_numeric(t.Trade_Volume)
    if not np.isfinite(t.volume).all():
        raise ValueError("Non-finite trade volume")
    # Permit regular, ISO and odd lot codes only, preserving the CTA/UTP distinction.
    t["regular"] = ((t.Source_of_Trade.eq("C") & t.Sale_Condition.str.fullmatch(" [ F] [ I]"))
                    | (t.Source_of_Trade.eq("N") & t.Sale_Condition.str.fullmatch("@[ F] [ I]")))
    t["regular"] &= t.Trade_Stop_Stock_Indicator.isin(["", "N"])
    bid, ask = _micro(q.Best_Bid_Price), _micro(q.Best_Offer_Price)
    q["twice_mid"], q["width"] = bid+ask, ask-bid
    q["valid"] = ((bid > 0) & (ask > bid) & q.participant.le(q.sip)
                  & pd.to_numeric(q.Best_Bid_Size).gt(0) & pd.to_numeric(q.Best_Offer_Size).gt(0)
                  & q.Best_Bid_Quote_Condition.eq("R") & q.Best_Offer_Quote_Condition.eq("R")
                  & q.Quote_Cancel_Correction.str.strip().eq("") & q.Security_Status_Indicator.str.strip().eq(""))
    q = q[["row", "Symbol", "sip", "valid", "twice_mid", "width"]]
    pre = _marks(t, q, 0)
    if pairs is not None:
        expected = dict(Symbol=t.Symbol, trade_row=t.row, trade_utc=t.sip, quote_utc=pre.sip,
                        quote_row=pre.row.astype("Int64"), correction=t.Trade_Correction_Indicator)
        if any(not pairs[key].reset_index(drop=True).equals(value) for key, value in expected.items()):
            raise ValueError("Prior NBBO disagrees with the audited sample")
    five = _marks(t, q, 300)
    audit = _score(t, pre, five, 300, 60)
    # Separately include at-midpoint trades and avoid conditioning on future quote availability.
    now = audit.reason.isin(["included", "midpoint", "close", "bad_mark", "stale_mark"])
    immediate = None
    if now.any():
        scale = 20_000. / pre.twice_mid[now]
        absolute = (2*t.price[now]-pre.twice_mid[now]).abs()
        immediate = dict(rows=int(now.sum()), quoted_bp=float((pre.width[now]*scale).mean()),
                         absolute_effective_bp=float((absolute*scale).mean()))
    short = _score(t, pre, _marks(t, q, 60), 60, 60)
    fresh = _score(t, pre, five, 300, 1)
    common = (audit.reason == "included") & (short.reason == "included")
    report = dict(cancellations=cancelled, trade_rows=len(t), quote_rows=len(q), immediate=immediate,
                  five_minutes=_summary(audit), one_minute=_summary(short),
                  five_minutes_fresh_1s=_summary(fresh),
                  common_five=_summary(audit[common]), common_one=_summary(short[common]))
    groups = audit[audit.reason == "included"].groupby("Symbol")
    by_symbol = groups[METRICS].mean().assign(included=groups.size()).reindex(sorted(t.Symbol.unique()))
    by_symbol["included"] = by_symbol.included.fillna(0).astype(int)
    by_symbol["total"] = t.groupby("Symbol").size()
    return report, by_symbol, audit


def from_archive(folder, *, include_volume=False):
    """Verify local sample files before evaluating them. No network access."""
    root = Path(folder)
    metadata = (root / "summary.json").read_bytes()
    info = json.loads(metadata)
    if info["date"] != "20260701" or info["zone"] != "America/New_York":
        raise ValueError("Expected the July 1 Daily TAQ study")
    inputs = {}
    for name in ("trades", "nbbo", "pairs"):
        raw = (root / f"{name}.parquet").read_bytes()
        if sha256(raw).hexdigest() != info[f"{name}_sha256"]:
            raise ValueError("TAQ archive checksum mismatch")
        inputs[name] = pd.read_parquet(BytesIO(raw))
    report, by_symbol, audit = study(inputs["trades"], inputs["nbbo"], inputs["pairs"])
    if (report["trade_rows"] != info["trade_rows"] or report["quote_rows"] != info["quote_rows"]
            or list(by_symbol.index) != info["paired_groups"]):
        raise ValueError("Inconsistent TAQ coverage")
    report["source_summary_sha256"] = sha256(metadata).hexdigest()
    if include_volume:
        trades = inputs["trades"]
        if not np.array_equal(trades.row, audit.trade_row):
            raise ValueError("Trade volume misaligned with the audit")
        audit["shares"] = pd.to_numeric(trades.Trade_Volume).to_numpy()
    return report, by_symbol, audit
