"""Individual USD futures inputs. No order routing or account state."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP, localcontext
import json
from pathlib import Path

import pandas as pd

from .datasets.calendar import FuturesCalendar
from .datasets.models import identifier, instant, price, session_date
from .instruments import Contract, InstrumentRegistry, effective_before


class FuturesChain:
    """One product, in expiry order, using terms fixed at each venue open."""

    def __init__(self, registry: InstrumentRegistry, calendar: FuturesCalendar, product: str):
        self.calendar = calendar
        self.product = identifier(product)
        self._contracts = {}
        self._marks = {}
        rows = ()
        for day in sorted(calendar.sessions.keys() | calendar.settlements.keys()):
            if day in calendar.sessions:
                rows = registry.futures_at_open(product, day, calendar.session(day).opens_at)
                self._contracts[day] = rows
            for row in rows:
                uid = row.instrument_id
                if (row.venue, row.calendar, row.settlement_currency) != (
                        calendar.venue, calendar.calendar, "USD"):
                    raise ValueError(f"{uid}: expected matching USD venue and calendar")
                if (row.last_trade not in calendar.sessions
                        or row.final_settlement not in calendar.settlements):
                    raise ValueError(f"{uid}: lifecycle outside supplied calendar")
                marks = self._marks.setdefault(uid, {})
                if day in calendar.settlements and day <= row.last_trade:
                    marks[day] = row
                if day == row.last_trade:
                    # Final clearing retains the last tradable terms, even after expiry.
                    marks[row.final_settlement] = row

    def contracts_on(self, day) -> tuple[Contract, ...]:
        return self._contracts[self.calendar.session(day).day]

    def contract_on(self, instrument_id, day) -> Contract:
        for row in self.contracts_on(day):
            if row.instrument_id == instrument_id:
                return row
        raise ValueError(f"{instrument_id}: not tradable on {day}")

    def settlement_days(self, instrument_id) -> tuple[date, ...]:
        return tuple(self._marks.get(instrument_id, ()))

    def settlement_terms(self, instrument_id, day) -> Contract:
        row = self._marks.get(instrument_id, {}).get(session_date(day))
        if row is None:
            raise ValueError(f"{instrument_id}: no scheduled settlement on {day}")
        return row

    def front(self, when, *, roll_sessions=0) -> Contract:
        """Skip the last N tradable sessions of each expiry, counting its last trade day."""
        if type(roll_sessions) is not int or roll_sessions < 0:
            raise ValueError("Expected nonnegative integer roll_sessions")
        day = self.calendar.session_at(when).day
        days = self.calendar.days
        threshold = bisect_left(days, day) + roll_sessions
        for row in self.contracts_on(day):
            if bisect_left(days, row.last_trade) >= threshold:
                return row
        raise ValueError(f"{self.product}: no eligible contract on {day}")


@dataclass(frozen=True, kw_only=True)
class _Publication:
    instrument_id: str
    published_at: pd.Timestamp
    available_at: pd.Timestamp
    source: str
    revision: str

    def __post_init__(self):
        identifier(self.instrument_id)
        for key in ("published_at", "available_at"):
            object.__setattr__(self, key, instant(getattr(self, key)))
        if any(not isinstance(v, str) or not v.strip() for v in (self.source, self.revision)):
            raise ValueError("Expected source and revision")

    @property
    def known_at(self):
        return max(self.published_at, self.available_at)


@dataclass(frozen=True, kw_only=True)
class Settlement(_Publication):
    """A published price for one clearing date, independent of any trade or close."""

    day: date
    price: Decimal
    kind: str

    def __post_init__(self):
        super().__post_init__()
        session_date(self.day)
        object.__setattr__(self, "price", price(self.price))
        if self.kind not in ("daily", "final"):
            raise ValueError("Expected daily or final settlement")


@dataclass(frozen=True, kw_only=True)
class MarginRequirement(_Publication):
    """Positive USD amounts per contract."""

    effective: date
    initial: Decimal
    maintenance: Decimal

    def __post_init__(self):
        super().__post_init__()
        session_date(self.effective)
        for key in ("initial", "maintenance"):
            value = price(getattr(self, key))
            if value.as_tuple().exponent < -2:
                raise ValueError("Expected USD margin in whole cents")
            object.__setattr__(self, key, value)
        if self.maintenance > self.initial:
            raise ValueError("Maintenance margin exceeds initial margin")


class FuturesInputs:
    """Immutable source rows indexed by contract, with explicit observation cutoffs."""

    def __init__(self, chain: FuturesChain, *, settlements, margins):
        self.chain = chain
        self._prices = {}
        self._margins = {}
        for row in settlements:
            if not isinstance(row, Settlement):
                raise ValueError("Expected Settlement records")
            uid, day = row.instrument_id, row.day
            terms = chain.settlement_terms(uid, day)
            if (row.kind == "final") != (day == terms.final_settlement):
                raise ValueError(f"{uid}: settlement kind disagrees with lifecycle on {day}")
            if row.published_at < chain.calendar.settlements[day]:
                raise ValueError(f"{uid}: publication before scheduled mark on {day}")
            versions = self._prices.setdefault((uid, day), {})
            if row.published_at in versions:
                raise ValueError(f"{uid}: ambiguous settlement revision on {day}")
            versions[row.published_at] = row
        for row in margins:
            if not isinstance(row, MarginRequirement):
                raise ValueError("Expected MarginRequirement records")
            uid = row.instrument_id
            schedule = chain.settlement_days(uid)
            if not schedule:
                raise ValueError(f"{uid}: unknown contract")
            if row.effective > chain.settlement_terms(uid, schedule[-1]).last_trade:
                raise ValueError(f"{uid}: margin effective after last trade")
            versions = self._margins.setdefault(uid, {})
            key = (row.effective, row.published_at)
            if key in versions:
                raise ValueError(f"{uid}: ambiguous margin revision")
            versions[key] = row

    @classmethod
    def read(cls, chain, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or set(data) != {"settlements", "margins"}:
            raise ValueError("Expected settlement and margin tables")

        def rows(name, model, field):
            if not isinstance(data[name], list):
                raise ValueError(f"Expected a {name} array")
            for i, raw in enumerate(data[name], 1):
                try:
                    raw[field] = date.fromisoformat(raw[field])
                    yield model(**raw)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid {name} row {i}: {exc}") from exc

        return cls(chain, settlements=rows("settlements", Settlement, "day"),
                   margins=rows("margins", MarginRequirement, "effective"))

    def settlement(self, instrument_id, day, *, as_of) -> Settlement:
        """Latest publication for this exact mark visible at the inclusive cutoff."""
        self.chain.settlement_terms(instrument_id, day)
        cutoff = instant(as_of)
        versions = self._prices.get((instrument_id, day), {})
        row = max((r for r in versions.values() if r.known_at <= cutoff),
                  key=lambda r: r.published_at, default=None)
        if row is None:
            raise ValueError(f"{instrument_id}: missing settlement on {day} as of {cutoff}")
        return row

    def margin(self, instrument_id, day) -> MarginRequirement:
        """Last effective requirement known strictly before this trading session."""
        self.chain.contract_on(instrument_id, day)
        versions = self._margins.get(instrument_id, {})
        row = effective_before(versions.values(), day, self.chain.calendar.session(day).opens_at)
        if row is None:
            raise ValueError(f"{instrument_id}: missing margin on {day}")
        return row


@dataclass(frozen=True)
class Variation:
    """One USD cash flow in a constant-position check, with its frozen inputs."""

    contract: Contract
    settlement: Settlement
    as_of: pd.Timestamp
    quantity: int
    basis: Decimal
    amount: Decimal


def variation_margin(inputs: FuturesInputs, instrument_id, *, entry_day, entry_price,
                     quantity: int, cutoffs: Mapping) -> tuple[Variation, ...]:
    """Check one signed position from the entry open through the last requested mark."""
    chain = inputs.chain
    entry = chain.contract_on(instrument_id, entry_day)
    if type(quantity) is not int or not quantity or quantity % entry.lot_size:
        raise ValueError("Expected a nonzero signed integer multiple of lot_size")
    schedule = [d for d in chain.settlement_days(instrument_id) if d >= entry_day]
    if not isinstance(cutoffs, Mapping) or not cutoffs or (
            sorted(session_date(d) for d in cutoffs) != schedule[:len(cutoffs)]):
        raise ValueError("Supply one cutoff per scheduled settlement from entry without gaps")

    def money(value):
        # Round the USD value of one contract at each endpoint before differencing.
        return (value * entry.multiplier).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    result = []
    basis = price(entry_price)
    with localcontext() as ctx:
        ctx.prec = 64 + len(Decimal(quantity).as_tuple().digits)
        if basis % entry.tick_size:
            raise ValueError("Entry price must be on the trading tick grid")
        for i, day in enumerate(schedule[:len(cutoffs)]):
            cutoff = instant(cutoffs[day])
            if i + 1 < len(schedule) and cutoff >= chain.calendar.settlements[schedule[i + 1]]:
                raise ValueError(f"{day}: cutoff must precede the next scheduled mark")
            contract = chain.settlement_terms(instrument_id, day)
            if contract.multiplier != entry.multiplier:
                raise ValueError(f"{day}: cannot carry across a multiplier change")
            mark = inputs.settlement(instrument_id, day, as_of=cutoff)
            amount = quantity * (money(mark.price) - money(basis))
            result.append(Variation(contract, mark, cutoff, quantity, basis, amount))
            basis = mark.price
    return tuple(result)
