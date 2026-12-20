"""Rebuild USD balances from executions with rational arithmetic and independent marks."""

from decimal import localcontext
from fractions import Fraction
from math import ceil

from .common import ZERO, check, dollars
from .equity import Policy, _schedule, replay_equities
from .groups import OrderGroup


def _interest(principal, rate, days):
    cents = Fraction(principal) * Fraction(rate) * days * 100 / 365
    return Fraction(int(cents + Fraction(1, 2)), 100)


def reconcile_equities(statements, sessions, orders, *, capital, policy=Policy()):
    """Check deterministic routing, then audit financing, trades and balances independently."""
    with localcontext() as ctx:
        ctx.prec = 96
        sessions, orders, statements = tuple(sessions), tuple(orders), tuple(statements)
        expected = replay_equities(sessions, orders, capital=capital, policy=policy)
        for row, ref in zip(statements, expected, strict=True):
            check(row.updates == ref.updates and row.fills == ref.fills and
                  row.working == ref.working, "order replay")
            check(row.groups == ref.groups, "group replay")
        _rebuild(statements, sessions, orders, dollars(capital), policy)
    return True


def _rebuild(statements, sessions, orders, capital, policy):
    cash = Fraction(capital)
    holdings, quantities, counts, paid = {}, {}, {}, {}
    groups = []
    previous = None
    forced = False
    for row, (session, commands) in zip(statements, _schedule(sessions, orders), strict=True):
        check(row.day == session.day, "session")
        interest = borrow = Fraction(0)
        if previous:
            days = (session.day - previous.day).days
            short = sum(-q * previous.closes[s] for s, q in holdings.items() if q < 0)
            interest = _interest(max(0, Fraction(short) - cash), policy.debit_rate, days)
            borrow = _interest(short, policy.borrow_rate, days)
        check((row.interest, row.borrow_fee) == (interest, borrow), "financing")
        cash -= interest + borrow

        if forced:
            required = {}
            for s, q in holdings.items():
                size = min(abs(q), session.capacity.get(s, abs(q)))
                if size and s in session.opens:
                    required[s] = -size if q > 0 else size
            check(len(row.fills) == len(required) and
                  {f.order.symbol: f.signed for f in row.fills} == required, "forced quantities")
        fees = ZERO
        volume = {}
        for fill in row.fills:
            order = fill.order
            s = order.symbol
            check(order.order_id.startswith("forced-") == forced, "forced order")
            check(fill.day == session.day and order.datetime.date() < fill.day and
                  fill.price == session.opens[s], "open")
            key = order.order_id
            volume[s] = volume.get(s, 0) + fill.quantity
            counts[key] = counts.get(key, 0) + 1
            quantities[key] = quantities.get(key, 0) + fill.quantity
            paid[key] = paid.get(key, ZERO) + fill.fee
            check(0 < fill.quantity and volume[s] <= session.capacity.get(s, volume[s]), "capacity")
            check(fill.sequence == counts[key] and quantities[key] <= order.quantity, "fill sequence")
            check(paid[key] == max(policy.minimum, policy.per_share * quantities[key]), "commission")
            fees += fill.fee
            holdings[s] = holdings.get(s, 0) + fill.signed
            cash -= Fraction(fill.price) * fill.signed + Fraction(fill.fee)
        positions = tuple(sorted((s, q) for s, q in holdings.items() if q))
        check(row.positions == positions and row.commissions == fees, "inventory or fees")
        values = [Fraction(session.closes[s]) * q for s, q in positions]
        gross, net = sum(map(abs, values)), sum(values)
        short = Fraction(gross - net, 2)
        nav = cash + net
        initial = Fraction(ceil(gross * Fraction(policy.initial) * 100), 100)
        maintenance = Fraction(ceil(gross * Fraction(policy.maintenance) * 100), 100)
        deficit = max(0, maintenance - nav)
        forced = bool(deficit or (forced and positions) or
                      any(q < -session.short_limits.get(s, 0) for s, q in positions))
        b = row.balance
        check((b.cash, b.long_value, b.short_value, b.nav, b.debit, b.initial, b.maintenance, b.deficit)
              == (cash, net + short, short, nav, max(0, short - cash), initial, maintenance, deficit),
              "balance")
        check(row.liquidating == forced and row.available == nav - initial - Fraction(row.reserved),
              "risk state")
        reserved = Fraction(0)
        for state in row.working:
            order = state.order
            key, s = order.order_id, order.symbol
            check(state.leaves > 0 and state.leaves + quantities.get(key, 0) == order.quantity
                  and state.paid == paid.get(key, ZERO), "leaves")
            old = holdings.get(s, 0)
            new = old + (state.leaves if order.direction == "BUY" else -state.leaves)
            change = (abs(new) - abs(old)) * Fraction(session.closes[s]) * Fraction(policy.initial)
            fees_left = max(policy.minimum, order.quantity * policy.per_share) - state.paid
            need = max(0, Fraction(ceil(change * 100), 100) + Fraction(fees_left))
            check(state.reserved == need, "order reservation")
            reserved += need
        check(row.reserved == reserved, "reservation")
        groups.extend(c for c in commands if isinstance(c, OrderGroup))
        for group, report in zip(groups, row.groups, strict=True):
            _check_group(group, report, quantities, session.closes)
        previous = session


def _check_group(group, report, quantities, marks):
    """Recover unmatched shares via the signed cross product of fills and target sizes."""
    a, b = group.first, group.second
    n, m = report.targets
    x, y = quantities.get(a.order_id, 0), quantities.get(b.order_id, 0)
    sa, sb = (1 if leg.direction == "BUY" else -1 for leg in (a, b))
    va, vb = marks[a.symbol], marks[b.symbol]
    spread = x * m - y * n
    u, v = Fraction(max(spread, 0), m) * sa, Fraction(max(-spread, 0), n) * sb
    check(report.signed == (x * sa, y * sb) and report.unmatched == (u, v), "unmatched shares")
    check(report.marked == (x * sa * va, y * sb * vb)
          and report.gross == x * va + y * vb and report.net == x * sa * va + y * sb * vb
          and report.residual_gross == abs(u) * Fraction(va) + abs(v) * Fraction(vb), "group exposure")
