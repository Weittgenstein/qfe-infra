"""Daily USD futures clearing. Only dated contracts enter inventory and cash flows."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_UP, localcontext

import pandas as pd

from ..datasets.models import instant, price, session_date
from ..futures import FuturesInputs, MarginRequirement, Settlement
from ..instruments import Contract
from .common import CENT, ZERO, Execution, check, dollars, validate_order


@dataclass(frozen=True)
class Correction:
    previous: Settlement
    revised: Settlement
    quantity: int
    amount: Decimal


@dataclass(frozen=True)
class Clearing:
    contract: Contract
    requirement: MarginRequirement
    mark: Settlement | None
    carried: int
    traded: int
    remaining: int
    variation: Decimal


@dataclass(frozen=True)
class Statement:
    day: date
    as_of: pd.Timestamp
    fills: tuple[Execution, ...]
    corrections: tuple[Correction, ...]
    clearing: tuple[Clearing, ...]
    fees: Decimal
    variation: Decimal
    cash: Decimal
    collateral: Decimal
    maintenance: Decimal
    available: Decimal
    deficit: Decimal
    nav: Decimal


def _schedule(inputs, orders, cutoffs):
    calendar = inputs.chain.calendar
    days = sorted(calendar.sessions.keys() | calendar.settlements.keys())
    selected = sorted(session_date(d) for d in cutoffs)
    if not selected or selected != [d for d in days if selected[0] <= d <= selected[-1]]:
        raise ValueError("Expected consecutive trading and clearing dates")
    by_close = {calendar.session(a).closes_at: b for a, b in zip(calendar.days, calendar.days[1:])}
    pending = {day: [] for day in selected}
    seen = set()
    for order in orders:
        validate_order(order)
        day = by_close.get(order.datetime)
        if day not in pending or calendar.session(day).opens_at <= order.datetime:
            raise ValueError("Submit at the previous venue close for a scheduled open")
        if order.order_id in seen:
            raise ValueError("Duplicate order ID")
        seen.add(order.order_id)
        pending[day].append(order)

    # Precompute the next observable boundary once for the whole venue calendar.
    next_start = {}
    boundary = None
    for day in reversed(days):
        next_start[day] = boundary
        boundary = calendar.session(day).opens_at if day in calendar.sessions else calendar.settlements[day]
    for day in selected:
        cutoff = instant(cutoffs[day])
        session = calendar.sessions.get(day)
        lower = max(t for t in (session.closes_at if session else None,
                                calendar.settlements.get(day)) if t is not None)
        following = next_start[day]
        if cutoff < lower or (following is not None and cutoff >= following):
            raise ValueError(f"{day}: cutoff must follow close and mark and precede next open or mark")
        yield day, cutoff, pending[day]


def _unit(value, terms):
    return (value * terms.multiplier).quantize(CENT, rounding=ROUND_HALF_UP)


def _requirements(positions, margins, field):
    return sum((abs(q) * getattr(margins[uid], field) for uid, q in positions.items()), ZERO)


def _revisions(inputs, bases, cutoff):
    # Once another mark is banked, the two endpoints of an older correction
    # cancel. The last endpoint still matters, even after final settlement.
    for uid, (mark, size, terms) in sorted(bases.items()):
        revised = inputs.settlement(uid, mark.day, as_of=cutoff)
        if revised != mark:
            amount = size * (_unit(revised.price, terms) - _unit(mark.price, terms))
            bases[uid] = revised, size, terms
            yield Correction(mark, revised, size, amount)


def _clear(inputs, orders, opens, cutoffs, capital, fee):
    chain = inputs.chain
    positions, bases, margins, contracts = {}, {}, {}, {}
    cash = capital
    for day, cutoff, batch in _schedule(inputs, orders, cutoffs):
        before = positions.copy()
        traded_cost = {}
        fills = []
        for uid in sorted(before.keys() | {o.symbol for o in batch}):
            if day in chain.calendar.sessions and (uid not in contracts or day <= contracts[uid].last_trade):
                terms = chain.contract_on(uid, day)
                if uid in before and contracts[uid].multiplier != terms.multiplier:
                    raise ValueError("Cannot carry across a multiplier change")
                contracts[uid] = terms
                margins[uid] = inputs.margin(uid, day)

        for order in batch:
            uid = order.symbol
            terms = chain.contract_on(uid, day)
            if day not in chain.settlement_days(uid):
                raise ValueError("Trading requires a same-day clearing mark")
            if uid not in opens.get(day, {}):
                raise ValueError(f"Missing {uid} open on {day}")
            value = price(opens[day][uid])
            if value % terms.tick_size or order.quantity % terms.lot_size:
                raise ValueError("Invalid tick or lot")
            fill = Execution(day, order, 1, order.quantity, value, fee * order.quantity)
            old = positions.get(uid, 0)
            positions[uid] = new = old + fill.signed
            cash -= fill.fee
            # Never spend an unbanked settlement gain at the open.
            if (abs(new) > abs(old) or new * old < 0) and cash < _requirements(positions, margins, "initial"):
                raise ValueError("Insufficient initial margin at open")
            traded_cost[uid] = traded_cost.get(uid, ZERO) + fill.signed * _unit(value, terms)
            fills.append(fill)

        corrections = tuple(_revisions(inputs, bases, cutoff))
        cash += sum((c.amount for c in corrections), ZERO)
        clearing = []
        for uid, size in sorted(positions.items()):
            terms = contracts[uid]
            old = before.get(uid, 0)
            mark, vm = None, ZERO
            if day in chain.settlement_days(uid):
                mark = inputs.settlement(uid, day, as_of=cutoff)
                opening_basis = old * _unit(bases[uid][0].price, terms) if old else ZERO
                vm = size * _unit(mark.price, terms) - opening_basis - traded_cost.get(uid, ZERO)
                if size:
                    bases[uid] = mark, size, terms
                else:
                    bases.pop(uid, None)
                if mark.kind == "final":
                    positions[uid] = 0
            if not positions[uid]:
                del positions[uid]
            clearing.append(Clearing(terms, margins[uid], mark, old, size - old, positions.get(uid, 0), vm))
        variation = sum((c.variation for c in clearing), ZERO)
        cash += variation
        initial = _requirements(positions, margins, "initial")
        maintenance = _requirements(positions, margins, "maintenance")
        yield Statement(day, cutoff, tuple(fills), corrections, tuple(clearing),
                        sum((f.fee for f in fills), ZERO), variation, cash, initial, maintenance,
                        cash - initial, max(ZERO, maintenance - cash), cash)


def clear_futures(inputs: FuturesInputs, orders, *, opens, cutoffs, capital, fee=0) -> tuple[Statement, ...]:
    """Execute in supplied order at the next venue open. Fail closed on invalid or unfunded trades."""
    with localcontext() as ctx:
        ctx.prec = 96
        return tuple(_clear(inputs, orders, opens, cutoffs, price(dollars(capital)), dollars(fee)))


def reconcile_futures(statements, inputs, orders, *, opens, cutoffs, capital, fee=0):
    """Independently revalue every historical trade against the latest visible endpoint."""
    with localcontext() as ctx:
        ctx.prec = 96
        return _audit(statements, inputs, orders, opens, cutoffs, price(dollars(capital)), dollars(fee))


def _cents(p, contract):
    # Independent integer reference, with half ties up for positive prices.
    return int(p * contract.multiplier * 100 + Decimal("0.5"))


def _audit(statements, inputs, orders, opens, cutoffs, capital, fee):
    chain = inputs.chain
    basis, previous, requirements, last_marks, contracts = {}, {}, {}, {}, {}
    total_fees = ZERO
    cash = capital
    schedules = _schedule(inputs, orders, cutoffs)
    for row, (day, cutoff, batch) in zip(statements, schedules, strict=True):
        check((row.day, row.as_of) == (day, cutoff), "date")
        expected = tuple(Execution(day, o, 1, o.quantity, price(opens[day][o.symbol]), fee * o.quantity)
                         for o in batch)
        check(row.fills == expected, "fills")
        fees = sum((f.fee for f in expected), ZERO)
        check(row.fees == fees, "fees")
        total_fees += fees
        sizes = {uid: qty for uid, (qty, _) in previous.items() if qty}
        for uid in sizes:
            prior = contracts[uid]
            if day in chain.calendar.sessions and day <= prior.last_trade:
                requirements[uid] = inputs.margin(uid, day)
                contracts[uid] = chain.contract_on(uid, day)
                check(contracts[uid].multiplier == prior.multiplier, "multiplier")
        for f in expected:
            uid = f.order.symbol
            term = chain.contract_on(uid, day)
            check(not (f.price % term.tick_size or f.quantity % term.lot_size), "terms")
            check(day in chain.settlement_days(uid), "clearing date")
            contracts[uid] = term
            requirements[uid] = inputs.margin(uid, day)
            # Each trade retains its own unit value even after flattening and re-entry.
            basis[uid] = basis.get(uid, 0) + f.signed * _cents(f.price, term)
            old = sizes.get(uid, 0)
            sizes[uid] = new = old + f.signed
            cash -= f.fee
            if abs(new) > abs(old) or old * new < 0:
                check(cash >= sum(abs(q) * requirements[s].initial for s, q in sizes.items()),
                      "opening margin")

        cumulative = initial = maintenance = variation = ZERO
        corrections, details = [], []
        for uid in sorted(basis):
            terms = contracts[uid]
            carried, old_profit = previous.get(uid, (0, ZERO))
            change = ZERO
            if uid in last_marks:
                last, qty = last_marks[uid]
                revised = inputs.settlement(uid, last.day, as_of=cutoff)
                if last != revised:
                    change = Decimal(qty * (_cents(revised.price, terms) - _cents(last.price, terms))) / 100
                    corrections.append(Correction(last, revised, qty, change))
                    last_marks[uid] = revised, qty
            remaining, profit = sizes.get(uid, 0), old_profit + change
            if uid in sizes:
                delta = remaining - carried
                mark = None
                if day in chain.settlement_days(uid):
                    mark = inputs.settlement(uid, day, as_of=cutoff)
                    profit = Decimal(remaining * _cents(mark.price, terms) - basis[uid]) / 100
                    last_marks.pop(uid, None)
                    if remaining:
                        last_marks[uid] = mark, remaining
                    if mark.kind == "final":
                        remaining = 0
                vm = profit - old_profit - change
                details.append(Clearing(terms, requirements[uid], mark, carried, delta, remaining, vm))
                variation += vm
                initial += abs(remaining) * requirements[uid].initial
                maintenance += abs(remaining) * requirements[uid].maintenance
            previous[uid] = remaining, profit
            cumulative += profit
        check(row.corrections == tuple(corrections), "corrections")
        check(row.clearing == tuple(details) and row.variation == variation, "clearing")
        cash = capital + cumulative - total_fees
        check((row.collateral, row.maintenance, row.available, row.deficit, row.cash, row.nav)
              == (initial, maintenance, cash - initial, max(ZERO, maintenance - cash), cash, cash), "balance")
    return True
