"""Independent close-to-next-open research ledger for complete, fixed-ticker USD snapshots."""
import csv
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, Inexact, localcontext
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from ..datasets.calendar import expected_sessions
from ..datasets.history import SecurityHistory
from ..datasets.models import DailyBar, identifier
from ..universe.membership import session_label


@dataclass(frozen=True)
class ReferenceDay:
    day: date
    positions: tuple[tuple[str, int], ...]
    cash: Decimal
    fees: Decimal
    nav: Decimal
    dividends: Decimal
    fills: tuple[tuple[str, int, Decimal, Decimal], ...]
    orders: tuple[tuple[str, int], ...]


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate snapshot key")
    return result


def read_complete_snapshot(snapshot):
    """Read the source decimals directly, independently of both execution engines."""
    root = Path(snapshot)
    manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if (not isinstance(manifest, dict) or type(manifest.get("format_version")) is not int
            or manifest["format_version"] != 2
            or manifest.get("currency") != "USD" or manifest.get("price_basis") != "raw"
            or not isinstance(manifest.get("files"), dict) or not manifest["files"]):
        raise ValueError("Expected a raw USD v2 snapshot")
    days = expected_sessions(manifest["exchange"], session_label(manifest["requested_start"]).date(),
                             session_label(manifest["requested_end"]).date())
    if not days:
        raise ValueError("Empty reference window")
    prices = {}
    for name, info in manifest["files"].items():
        symbol = identifier(name.removesuffix(".csv"))
        if not name.endswith(".csv") or (root/name).is_symlink():
            raise ValueError("Expected a local ticker CSV")
        raw = (root/name).read_bytes()
        if info["sha256"] != sha256(raw).hexdigest():
            raise ValueError("Snapshot checksum mismatch")
        rows = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
        if rows.fieldnames != ["datetime", "open", "high", "low", "close", "volume",
                               "div_cash", "split_factor"]:
            raise ValueError("Expected daily action columns")
        bars = {}
        for row in rows:
            if (None in row or None in row.values() or not row["volume"].isdecimal()
                    or any(not v.isascii() or "_" in v or v != v.strip() for v in row.values())):
                raise ValueError("Malformed reference quote")
            d = session_label(row["datetime"]).date()
            if d in bars:
                raise ValueError("Duplicate reference date")
            bars[d] = DailyBar(d, row["open"], row["high"], row["low"], row["close"],
                               int(row["volume"]), row["div_cash"], row["split_factor"])
        if bars.keys() != days or type(info["rows"]) is not int or len(bars) != info["rows"]:
            raise ValueError("Reference requires complete calendar coverage for every ticker")
        if any(key in info and info[key] != expected.isoformat()
               for key, expected in (("first_session", min(days)), ("last_session", max(days)))):
            raise ValueError("Snapshot bounds mismatch")
        prices[symbol] = bars
    return sorted(days), prices


def _members(day, symbols, history):
    if history is None:
        return set(symbols)
    facts = history.as_of(day)
    if set(symbols) != facts.keys() or any(
        row.get("ticker") != uid or row["delisted"] or row.get("suspended")
        for uid, row in facts.items()
    ):
        raise ValueError("Reference requires fixed identities without suspension or delisting")
    return {uid for uid, row in facts.items() if row["member"]}


def reference(snapshot: str | Path, *, quantity: int = 7,
              history: SecurityHistory | None = None) -> tuple[ReferenceDay, ...]:
    """Buy once per eligible symbol, mark at every close, retain final unexecuted orders."""
    if type(quantity) is not int or quantity <= 0:
        raise ValueError("Expected a positive integer quantity")
    try:
        days, prices = read_complete_snapshot(snapshot)
    except (KeyError, TypeError, csv.Error):
        raise ValueError("Malformed snapshot metadata or CSV") from None
    symbols = sorted(prices)
    balances = []
    holdings = {}
    pending = ()
    cash, fees = Decimal(100_000), Decimal(0)
    with localcontext(prec=96) as ctx:
        ctx.traps[Inexact] = True
        fee = max(Decimal("1.01"), quantity*Decimal("0.02"))
        for day in days:
            bars = {s: prices[s][day] for s in symbols}
            members = _members(day, symbols, history)
            dividends = sum((shares*bars[s].div_cash for s, shares in holdings.items()), Decimal(0))
            cash += dividends
            for s, shares in holdings.items():
                numerator, denominator = bars[s].split_factor.as_integer_ratio()
                updated, fraction = divmod(shares*numerator, denominator)
                if fraction:
                    raise ValueError("Reference does not model fractional shares")
                holdings[s] = updated

            fills = []
            for s, q in pending:
                if s not in members or bars[s].split_factor != 1:
                    continue
                opening = bars[s].open
                cash -= opening*q + fee
                if cash < 0:
                    raise ValueError("Unfunded opening outside reference scope")
                holdings[s] = q
                fees += fee
                fills.append((s, q, opening, fee))

            nav = cash + sum(bars[s].close*q for s, q in holdings.items())
            pending = tuple((s, quantity) for s in symbols
                            if s in members and s not in holdings and bars[s].volume > 0)
            if sum(bars[s].close*q + fee for s, q in pending) > cash:
                raise ValueError("Unfunded close outside reference scope")
            balances.append(ReferenceDay(day, tuple(sorted(holdings.items())), cash, fees, nav,
                                         dividends, tuple(fills), pending))
    return tuple(balances)
