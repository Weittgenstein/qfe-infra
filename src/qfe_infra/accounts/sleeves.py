"""Three virtual USD books settled through one Phase 15 cash account."""
from dataclasses import asdict, dataclass
from decimal import localcontext
from math import isfinite

import numpy as np
import pandas as pd

from ..event import OrderEvent
from ..risk.optimizer import Limits, optimize
from .audit import reconcile_equities
from .common import CENT, check, dollars
from .equity import EquityStatement, Policy, Session, _Account, _schedule

NAMES = ("trend", "reversal", "low_vol")
FEES = Policy(minimum="1.01", per_share=".02")
CAPITAL = 100_000
# Risk checks are deliberately separate from this menu of possible requests.
REQUESTS = {"fixed": 4500, "minimum": 4500, "reduce": 2500, "expand": 6000}


def _cents(value):
    return int(value * 100)


def split(amount, sizes):
    """Nonnegative integer lots or cents. Ties go to the earlier declared book."""
    total = sum(sizes)
    if type(amount) is not int or amount < 0 or any(type(q) is not int or q < 0 for q in sizes):
        raise ValueError("Expected nonnegative integer amounts")
    if not amount:
        return (0,)*len(sizes)
    if not total:
        raise ValueError("Cannot allocate without recipients")
    shares = [amount*q//total for q in sizes]
    ranked = sorted(range(len(sizes)), key=lambda i: -(amount*sizes[i] % total))
    for i in ranked[:amount-sum(shares)]:
        shares[i] += 1
    return tuple(shares)


@dataclass(frozen=True)
class Allocation:
    internal: tuple[int, ...]
    external: tuple[int, ...]
    costs: tuple[int, ...]


def allocate(requests, fill, fee):
    """Cross at the opening print, then pro-rate only the actual market fill."""
    if any(type(q) is not int for q in (*requests, fill)) or (not fill and fee):
        raise ValueError("Invalid fill")
    buys = tuple(max(q, 0) for q in requests)
    sells = tuple(max(-q, 0) for q in requests)
    crossed = min(sum(buys), sum(sells))
    internal = tuple(b-s for b, s in zip(split(crossed, buys), split(crossed, sells), strict=True))
    residual = [abs(q-x) for q, x in zip(requests, internal, strict=True)]
    if fill*sum(requests) < 0 or abs(fill) > sum(residual):
        raise ValueError("Unexpected market quantity")
    lots = split(abs(fill), residual)
    external = tuple(q if fill >= 0 else -q for q in lots)
    return Allocation(internal, external, split(fee, lots))


@dataclass(frozen=True)
class Context:
    day: str
    nav: int
    cash: int
    symbols: tuple[str, ...]
    prices: tuple[int, ...]
    positions: tuple[tuple[int, ...], ...]
    picks: tuple[int, ...]
    observations: int
    covariance: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Plan:
    context: Context
    intent: str
    weights: tuple[int, ...]
    targets: tuple[tuple[int, ...], ...]
    rejection: str = ""


@dataclass(frozen=True)
class Book:
    name: str
    positions: tuple[int, ...]
    cash: int
    nav: int
    transfer: int
    fees: int
    pnl: int
    internal: tuple[int, ...]
    external: tuple[int, ...]


@dataclass(frozen=True)
class Statement:
    net: EquityStatement
    books: tuple[Book, ...]
    plan: Plan | None


@dataclass(frozen=True)
class Replay:
    ledger: tuple[Statement, ...]
    orders: tuple[OrderEvent, ...]


def _context(ledger, sessions, balance, positions):
    """Five-close momentum/reversal and ten-return variance, using realized sleeve P&L."""
    symbols = tuple(sorted(sessions[-1].closes))
    prices = [[_cents(row.closes[s]) for s in symbols] for row in sessions[-11:]]
    changes = np.diff(prices, axis=0)/np.array(prices[:-1])
    ranks = np.argsort(np.array(prices[-1])/prices[-6], kind="stable")
    picks = (int(ranks[-1]), int(ranks[0]), int(changes.var(axis=0).argmin()))
    # Previous close NAV is the denominator. Subtract capital flows via the P&L field.
    past = ledger[-21:]
    history = [[b.pnl/a.nav for a, b in zip(first, second, strict=True)]
               for first, second in zip(past, past[1:])]
    cov = np.cov(history, rowvar=False)*252
    matrix = .8*cov + .2*np.diag(cov.diagonal()) + 1e-8*np.eye(len(NAMES))
    return Context(sessions[-1].day.isoformat(), _cents(balance.nav), _cents(balance.cash),
                   symbols, tuple(prices[-1]), positions, picks, len(history),
                   tuple(tuple(map(float, row)) for row in matrix))


def _risk(ctx, weights, exposure, targets, policy):
    """Check both continuous requests and rounded executable exposure at this close."""
    if sum(weights) != 10000 or min(weights) < 1000 or max(weights) > 4500:
        return "capital_limit"
    if exposure > 4800:
        return "gross_limit"
    buys = fees = sells = 0
    for j, price in enumerate(ctx.prices):
        target = sum(t[j] for t in targets)
        if target*price*100 > ctx.nav*42:
            return "symbol_limit"
        delta = target-sum(p[j] for p in ctx.positions)
        buys += max(0, delta)*price
        sells += max(0, -delta)*price
        if delta:
            fees += _cents(policy.commission(abs(delta)))
    if max(buys, sells)*100 > ctx.nav*50:
        return "turnover_limit"
    if buys+fees > ctx.cash:
        return "cash_limit"
    return ""


def plan(ctx, intent, *, policy=FEES):
    if type(intent) is not str or intent not in REQUESTS:
        raise ValueError("Unknown allocation intent")
    if intent == "fixed":
        weights = split(10000, (1, 1, 1))
    else:
        matrix = pd.DataFrame(ctx.covariance, index=NAMES, columns=NAMES)
        try:
            solution = optimize(matrix, limits=Limits(max_weight=.45))
        except ValueError:
            return Plan(ctx, intent, (), (), "infeasible")
        if (not solution.index.equals(matrix.index) or not all(isfinite(w) and 0 <= w <= .45+1e-10
                                                                for w in solution)
                or abs(solution.sum()-1) > 1e-9):
            return Plan(ctx, intent, (), (), "capital_limit")
        weights = split(10000, [round(w*10**10) for w in solution])
    return _targets(ctx, intent, weights, REQUESTS[intent], policy)


def _targets(ctx, intent, weights, exposure, policy):
    targets = tuple(tuple(ctx.nav*w*exposure//(10**8*price) if j == pick else 0
                          for j, price in enumerate(ctx.prices))
                    for w, pick in zip(weights, ctx.picks, strict=True))
    reason = _risk(ctx, weights, exposure, targets, policy)
    return Plan(ctx, intent, weights, targets, reason)


def _decision(ctx, intent, policy, sessions, closed):
    # Research-only policy with a longer price window and finalized prior alerts.
    # REQUESTS is also an authorization menu for paper and model callers.
    if type(intent) is str and intent == "risk_budget":
        from .strategy_operation import budget_plan
        return budget_plan(ctx, sessions, closed, policy)
    return plan(ctx, intent, policy=policy)


def orders_for(proposal):
    if proposal is None or proposal.rejection:
        return ()
    ctx = proposal.context
    orders = []
    for j, symbol in enumerate(ctx.symbols):
        delta = sum(t[j]-p[j] for t, p in zip(proposal.targets, ctx.positions, strict=True))
        if delta:
            orders.append(OrderEvent(f"net-{ctx.day}-{j}", "joint", symbol, pd.Timestamp(ctx.day, tz="UTC"),
                                     "MKT", abs(delta), "BUY" if delta > 0 else "SELL"))
    return tuple(orders)


def _open(prior, pending, session, fills, cash):
    """Settle crosses even when the external order fails. Missing prints block both."""
    executions = {f.order.symbol: f for f in fills}
    working = pending is not None and not pending.rejection
    columns = []
    for j, symbol in enumerate(sorted(session.closes)):
        req = [pending.targets[i][j]-b.positions[j] if working and symbol in session.opens else 0
               for i, b in enumerate(prior)]
        fill = executions.get(symbol)
        columns.append(allocate(req, fill.signed if fill else 0, _cents(fill.fee) if fill else 0))
    pooled = split(cash, pending.weights) if working else tuple(b.cash for b in prior)
    closes = [_cents(session.closes[s]) for s in sorted(session.closes)]
    opens = [_cents(session.opens.get(s, 0)) for s in sorted(session.closes)]
    rows = []
    for i, old in enumerate(prior):
        internal = tuple(c.internal[i] for c in columns)
        external = tuple(c.external[i] for c in columns)
        fees = sum(c.costs[i] for c in columns)
        changes = [a+b for a, b in zip(internal, external, strict=True)]
        shares = tuple(q+d for q, d in zip(old.positions, changes, strict=True))
        settlement = old.cash - sum(d*p for d, p in zip(changes, opens, strict=True)) - fees
        transfer = pooled[i]-settlement
        nav = pooled[i]+sum(q*p for q, p in zip(shares, closes, strict=True))
        if nav <= 0 or min(shares) < 0:
            raise ValueError("Cannot estimate returns on an unfunded book")
        rows.append(Book(old.name, shares, pooled[i], nav, transfer, fees, nav-old.nav-transfer,
                         internal, external))
    return tuple(rows)


def _initial(capital, n):
    zeros = (0,)*n
    return tuple(Book(name, zeros, c, c, 0, 0, 0, zeros, zeros)
                 for name, c in zip(NAMES, split(_cents(capital), (1, 1, 1)), strict=True))


def replay(sessions, decide, *, capital=CAPITAL, policy=FEES):
    """A host callback receives one immutable close snapshot every five sessions."""
    sessions = tuple(sessions)
    _schedule(sessions, ())
    capital = dollars(capital)
    if (capital < 100 or len(sessions[0].closes) < 2 or any(s.capacity for s in sessions)
            or policy.initial != 1 or policy.debit_rate or policy.borrow_rate):
        raise ValueError("Require unlevered USD books, unlimited volume and at least two symbols")
    ledger, history, orders = [], [], []
    initial = _initial(capital, len(sessions[0].closes))
    with localcontext() as decimal:
        decimal.prec = 96
        account = _Account(capital, policy)
        for i, session in enumerate(sessions):
            proposal = None

            def submit(balance, fills):
                nonlocal proposal
                pending = ledger[-1].plan if ledger else None
                prior = ledger[-1].books if ledger else initial
                books = _open(prior, pending, session, fills, _cents(balance.cash))
                history.append(books)
                if i >= 10 and i % 5 == 0:
                    ctx = _context(history, sessions[i-10:i+1], balance, tuple(b.positions for b in books))
                    choice = decide(ctx)
                    if choice is not None:
                        proposal = _decision(ctx, choice, policy, sessions[max(i-25, 0):i+1],
                                             tuple(ledger[-5:]))
                batch = orders_for(proposal)
                orders.extend(batch)
                return batch

            net = account.step(session, sessions[i-1] if i else None, (), at_close=submit)
            ledger.append(Statement(net, history[-1], proposal))
    run = Replay(tuple(ledger), tuple(orders))
    reconcile(run, sessions, capital=capital, policy=policy)
    return run


def reconcile(run, sessions, *, capital=CAPITAL, policy=FEES):
    """Rebuild the external account and check every sleeve independently by mark-to-market."""
    sessions = tuple(sessions)
    reconcile_equities((r.net for r in run.ledger), sessions, run.orders, capital=capital, policy=policy)
    symbols = tuple(sorted(sessions[0].closes))
    prior = _initial(dollars(capital), len(symbols))
    previous, pending, history, orders = sessions[0], None, [], []
    for i, (row, day) in enumerate(zip(run.ledger, sessions, strict=True)):
        net, books = row.net, row.books
        check(tuple(b.name for b in books) == NAMES, "book identity")
        check(sum(b.cash for b in books) == _cents(net.balance.cash), "net cash")
        check(sum(b.fees for b in books) == _cents(net.commissions), "net fees")
        check(sum(b.transfer for b in books) == 0, "capital flows")
        check(sum(b.nav for b in books) == _cents(net.balance.nav), "net NAV")
        check(books == _open(prior, pending, day, net.fills, _cents(net.balance.cash)), "lot and fee policy")
        for j, symbol in enumerate(symbols):
            check(sum(b.positions[j] for b in books) == dict(net.positions).get(symbol, 0), "net shares")
            check(sum(b.internal[j] for b in books) == 0, "internal cross")
            check(sum(b.external[j] for b in books) == sum(f.signed for f in net.fills
                                                         if f.order.symbol == symbol), "external shares")
        for old, b in zip(prior, books, strict=True):
            check(b.cash >= 0 and min(b.positions) >= 0 and b.nav > 0, "unfunded book")
            pnl = -b.fees
            for j, s in enumerate(symbols):
                bought = b.positions[j]-old.positions[j]
                check(bought == b.internal[j]+b.external[j], "position change")
                pnl += old.positions[j]*_cents(day.closes[s]-previous.closes[s])
                if bought:
                    pnl += bought*_cents(day.closes[s]-day.opens[s])
            check(b.pnl == pnl and b.nav == old.nav+b.transfer+pnl, "daily attribution")
        history.append(books)
        pending = row.plan
        if pending:
            check(i >= 10 and i % 5 == 0, "decision clock")
            ctx = _context(history, sessions[i-10:i+1], net.balance, tuple(b.positions for b in books))
            check(pending == _decision(ctx, pending.intent, policy, sessions[max(i-25, 0):i+1],
                                       run.ledger[i-5:i]), "optimization")
            orders.extend(orders_for(pending))
        previous, prior = day, books
    check(tuple(orders) == run.orders, "net instructions")
    return True


def synthetic(seed=21401, periods=72):
    symbols = ("A", "B", "C")
    rng = np.random.default_rng(seed)
    levels = np.array([6000, 10000, 8500])
    result = []

    def prices(cents):
        return dict(zip(symbols, (int(p)*CENT for p in cents), strict=True))

    for day in pd.bdate_range("2022-01-03", periods=periods):
        opening = np.rint(levels*np.exp(rng.normal(0, .004, size=3)))
        levels = np.rint(opening*np.exp(rng.normal(.0002, [.018, .013, .009])))
        result.append(Session(day.date(), prices(opening), prices(levels)))
    return tuple(result)


def metrics(run):
    """Integer cents and shares, including terminal working orders."""
    rows = run.ledger
    return dict(nav=_cents(rows[-1].net.balance.nav),
                fees=sum(_cents(row.net.commissions) for row in rows),
                books={name: dict(pnl=sum(r.books[i].pnl for r in rows),
                                  fees=sum(r.books[i].fees for r in rows),
                                  transfers=sum(r.books[i].transfer for r in rows))
                       for i, name in enumerate(NAMES)},
                crossed=sum(max(q, 0) for r in rows for b in r.books for q in b.internal),
                traded=sum(f.quantity for r in rows for f in r.net.fills),
                rejected=sum(bool(r.plan and r.plan.rejection) for r in rows),
                unfilled=sum(u.status in ("CANCELLED", "REJECTED") for r in rows for u in r.net.updates),
                pending=len(rows[-1].net.working))


def journal(run):
    """Portable mark, intent, order and execution records, with decimal dollars as strings."""
    return [dict(day=str(r.net.day), nav=_cents(r.net.balance.nav), cash=_cents(r.net.balance.cash),
                 positions=dict(r.net.positions), books=[asdict(b) for b in r.books],
                 plan=asdict(r.plan) if r.plan else None,
                 orders=[dict(id=u.order.order_id, symbol=u.order.symbol, side=u.order.direction,
                              quantity=u.order.quantity, status=u.status, reason=u.reason) for u in r.net.updates],
                 fills=[dict(id=f.order.order_id, quantity=f.signed, price=str(f.price), fee=str(f.fee))
                        for f in r.net.fills]) for r in run.ledger]
