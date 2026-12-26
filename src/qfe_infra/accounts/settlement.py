"""Replay cash obligations separately from the existing immediate-credit accounts.

All amounts are signed from the investor's perspective in local major currency
units. Postings carry gross amounts, with costs stated as positive deductions.
Only flows and linked payments change settled cash.
"""
from dataclasses import dataclass, field
from decimal import Decimal, Inexact, InvalidOperation, localcontext
from types import MappingProxyType
from typing import Mapping

import pandas as pd

from ..datasets.models import instant, price
from .common import ZERO


def _currency(code):
    if (not isinstance(code, str) or len(code) != 3 or not code.isascii()
            or not code.isalpha() or not code.isupper()):
        raise ValueError("Use a three-letter uppercase currency code")
    return code


def _amount(value):
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise ValueError("Use exact decimal money")
    try:
        amount = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("Invalid posting amount") from exc
    price(amount.copy_abs(), allow_zero=True)
    return amount


@dataclass(frozen=True, kw_only=True)
class _Dated:
    currency: str
    at: pd.Timestamp
    known_at: pd.Timestamp

    def __post_init__(self):
        _currency(self.currency)
        object.__setattr__(self, "at", instant(self.at))
        object.__setattr__(self, "known_at", instant(self.known_at))
        if self.known_at < self.at:
            raise ValueError("An announcement cannot stand in for an actual posting or mark")


@dataclass(frozen=True, kw_only=True)
class Posting(_Dated):
    """A complete revision of a flow, trade, dividend, payment or informational memo."""

    key: str
    kind: str
    amount: Decimal
    revision: int = 1
    fee: Decimal = ZERO
    withheld: Decimal = ZERO
    settles: str | None = None
    due_at: pd.Timestamp | None = None

    def __post_init__(self):
        super().__post_init__()
        if (not isinstance(self.key, str) or not self.key.strip()
                or type(self.revision) is not int or self.revision < 1):
            raise ValueError("Expected a stable posting key and a positive revision")
        if self.kind not in {"trade", "dividend", "flow", "payment", "memo"}:
            raise ValueError("Unknown posting kind")
        object.__setattr__(self, "amount", _amount(self.amount))
        object.__setattr__(self, "fee", price(self.fee, allow_zero=True))
        object.__setattr__(self, "withheld", price(self.withheld, allow_zero=True))
        if not self.amount or (self.kind == "dividend" and self.amount < self.withheld):
            raise ValueError("Expected nonzero posting and nonnegative net dividend")
        if (self.fee and self.kind != "trade") or (self.withheld and self.kind != "dividend"):
            raise ValueError("Charge fees on trades and withholding on dividends")
        if self.kind == "payment":
            if not isinstance(self.settles, str) or not self.settles.strip():
                raise ValueError("Link a payment to its economic obligation")
        elif self.settles is not None:
            raise ValueError("Only payments settle an obligation")
        if self.due_at is not None:
            object.__setattr__(self, "due_at", instant(self.due_at))
            if self.kind not in {"trade", "dividend"} or self.due_at < self.at:
                raise ValueError("Invalid scheduled settlement")

    @property
    def identity(self):
        """Stable fields shared by all revisions of this booking."""
        return self.key, self.kind, self.at, self.currency, self.settles


@dataclass(frozen=True, kw_only=True)
class Holdings(_Dated):
    """Aggregate trade-date security value in one currency, excluding accrued rights."""

    value: Decimal

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "value", price(self.value, allow_zero=True))


@dataclass(frozen=True, kw_only=True)
class Fixing(_Dated):
    """Base currency units per one unit of currency."""

    base: str
    rate: Decimal

    def __post_init__(self):
        super().__post_init__()
        if self.currency == _currency(self.base):
            raise ValueError("Base currency translates at par")
        object.__setattr__(self, "rate", price(self.rate))


@dataclass(frozen=True)
class Wallet:
    settled: Decimal
    available: Decimal
    receivable: Decimal
    payable: Decimal
    pending_dividends: Decimal
    outstanding: Mapping[str, Decimal]
    fees: Decimal
    withheld: Decimal
    memos: Decimal
    holdings: Holdings | None
    nav: Decimal
    fixing: Fixing | None


@dataclass(frozen=True)
class Statement:
    as_of: pd.Timestamp
    base: str
    postings: tuple[Posting, ...]
    wallets: Mapping[str, Wallet]
    nav: Decimal
    external_flows: Decimal
    # Retain every visible vintage, including any superseded after the earlier
    # cutoff. Sets discard exact duplicates without assigning an import order.
    receipts: frozenset[Posting] = field(repr=False)
    marks: frozenset[Holdings] = field(repr=False)
    fixings: frozenset[Fixing] = field(repr=False)

    def gain_since(self, earlier):
        """Change in base wealth net of contributions, including FX effects."""
        if earlier.base != self.base or earlier.as_of >= self.as_of:
            raise ValueError("Use ordered statements in the same base currency")
        opening = statement(self.receipts, as_of=earlier.as_of, base=self.base,
                            marks=self.marks, fixings=self.fixings)
        if opening != earlier:
            raise ValueError("Inconsistent account history across statements")
        with localcontext() as ctx:
            ctx.prec = 96
            ctx.traps[Inexact] = True
            return self.nav - earlier.nav - (self.external_flows - earlier.external_flows)


def _select(postings):
    """Highest visible revision wins even if an old receipt arrived later."""
    versions, identity = {}, {}
    for row in postings:
        if versions.setdefault((row.key, row.revision), row) != row:
            raise ValueError(f"Conflicting receipt for {row.key}")
        if identity.setdefault(row.key, row.identity) != row.identity:
            raise ValueError(f"Changed posting identity for {row.key}")
    return {key: versions[key, rev] for key, rev in sorted(versions)}


def _vintages(values):
    """Reject ambiguous vintages among values knowable by the cutoff."""
    versions = {}
    for item in values:
        key = item.at, item.known_at
        if versions.setdefault(key, item) != item:
            raise ValueError("Ambiguous mark or fixing")
    return versions


def _translate_flows(rows, quotes):
    """Sweep receipt time once, retaining the latest observed market timestamp."""
    times = sorted(quotes, key=lambda q: q.known_at)
    flows = sorted((p for p in rows if p.kind == "flow"), key=lambda p: p.at)
    total = ZERO
    i = 0
    best = None
    for flow in flows:
        while i < len(times) and times[i].known_at <= flow.at:
            quote = times[i]
            if best is None or quote.at >= best.at:
                best = quote
            i += 1
        if best is None:
            raise ValueError(f"No contemporaneous fixing for flow {flow.key}")
        total += flow.amount * best.rate
    return total


def _wallet(rows, holding, fixing):
    claims = {p.key: p for p in rows if p.kind in {"trade", "dividend"}}
    for item in claims.values():
        if item.kind == "trade" and (holding is None or holding.at < item.at):
            raise ValueError("Need holdings reflecting the latest trade, including a zero balance")
    pending = {k: p.amount - p.fee - p.withheld for k, p in claims.items()}
    settled = ZERO
    for p in rows:
        if p.kind == "payment":
            claim = claims.get(p.settles)
            if claim is None or p.at < claim.at:
                raise ValueError("Payment lacks an earlier obligation in the same currency")
            left = pending[p.settles]
            if p.amount * left <= 0 or abs(p.amount) > abs(left):
                raise ValueError("Payment direction or amount exceeds pending obligation")
            # Cash moves by d and the outstanding amount by -d, conserving net wealth.
            pending[p.settles] -= p.amount
            settled += p.amount
        elif p.kind == "flow":
            settled += p.amount

    pending = {k: v for k, v in pending.items() if v}
    rights = sum((v for k, v in pending.items() if claims[k].kind == "dividend"), ZERO)
    receivable = sum((v for v in pending.values() if v > 0), ZERO)
    payable = sum((-v for v in pending.values() if v < 0), ZERO)
    nav = settled + receivable - payable + (holding.value if holding else ZERO)
    return Wallet(settled, settled - payable, receivable, payable, rights, MappingProxyType(pending),
                  sum((p.fee for p in rows), ZERO), sum((p.withheld for p in rows), ZERO),
                  sum((p.amount for p in rows if p.kind == "memo"), ZERO), holding, nav, fixing)


def statement(postings, *, as_of, base, marks=(), fixings=()):
    """Reconstruct an as-known balance from full histories of postings and valuations.

    Use direct FX quotes visible at each flow date and at the statement cutoff.
    A printed due date does not transfer cash. A negative available balance
    signals a funding shortfall even if incoming payments would cover it later.
    """
    cutoff = instant(as_of)
    base = _currency(base)
    receipts = frozenset(p for p in postings if p.known_at <= cutoff)
    marks = frozenset(m for m in marks if m.known_at <= cutoff)
    fixings = frozenset(q for q in fixings if q.known_at <= cutoff and q.base == base)
    rows = _select(receipts)
    currencies = {p.currency for p in rows.values()} | {m.currency for m in marks}
    wallets = {}
    nav = flows = ZERO
    with localcontext() as ctx:
        ctx.prec = 96
        ctx.traps[Inexact] = True
        for currency in sorted(currencies):
            local = [p for p in rows.values() if p.currency == currency]
            values = _vintages(m for m in marks if m.currency == currency)
            holding = values[max(values)] if values else None
            quotes = _vintages(q for q in fixings if q.currency == currency)
            fixing = quotes[max(quotes)] if quotes else None
            wallet = _wallet(local, holding, fixing)
            wallets[currency] = wallet
            if currency == base:
                nav += wallet.nav
                flows += sum((p.amount for p in local if p.kind == "flow"), ZERO)
            else:
                if fixing is None:
                    raise ValueError(f"No eligible {base} fixing for {currency}")
                nav += wallet.nav * fixing.rate
                flows += _translate_flows(local, quotes.values())
    return Statement(cutoff, base, tuple(rows.values()), MappingProxyType(wallets),
                     nav, flows, receipts, marks, fixings)
