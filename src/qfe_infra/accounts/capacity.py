"""Phase 26. One-open capacity stress with identical parent orders across scenarios."""
import csv
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal, ROUND_CEILING, localcontext
from pathlib import Path

import pandas as pd

from ..datasets.models import DailyBar, identifier, instant, price, session_date
from ..event import OrderEvent
from ..experiments.archive import canonical, checksum, digest, revision
from ..paper.reference import read_complete_snapshot
from .audit import reconcile_equities
from .common import CENT, ZERO, dollars
from .equity import Policy, Session, replay_equities

D = Decimal
GRID = (100_000, 1_000_000, 5_000_000, 10_000_000, 25_000_000, 50_000_000,
        100_000_000, 250_000_000, 500_000_000)
MIN_FILL = D(".95")
MAX_BPS = D("25")
WEIGHTS = (D("1.10"), D("-.40"))
RULE = "2019 first session monthly, five-session raw reversal, 20-session ADV, mark at t+2 close"
COSTS = ("delay", "spread", "impact", "rounding", "opportunity", "commissions", "borrow", "interest")


@dataclass(frozen=True)
class Locate:
    """Terms offered at the decision close, committed through the two-session mark."""
    day: date
    symbol: str
    published_at: pd.Timestamp
    available_at: pd.Timestamp
    shares: int | None
    annual: Decimal | None

    def __post_init__(self):
        session_date(self.day)
        identifier(self.symbol)
        for k in ("published_at", "available_at"):
            object.__setattr__(self, k, instant(getattr(self, k)))
        if self.shares is not None and (type(self.shares) is not int or self.shares < 0):
            raise ValueError("Invalid locate quantity")
        if self.annual is not None:
            object.__setattr__(self, "annual", price(self.annual, allow_zero=True))


def read_locates(path):
    """A missing field is unknown. A zero quantity states that no shares are available."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, []) != ["day", "symbol", "published_at", "available_at", "shares", "annual"]:
            raise ValueError("Expected stock loan CSV columns")
        return tuple(Locate(date.fromisoformat(d), s, published, available,
                            int(q) if q else None, rate or None)
                     for d, s, published, available, q, rate in reader)


def visible(offers, day, symbol, as_of):
    """A newly received older publication cannot overwrite a newer published offer."""
    cutoff = instant(as_of)
    if cutoff.tz_convert("America/New_York").date() != day:
        raise ValueError("Expected a cutoff within the decision session date")
    rows = [r for r in offers if r.day == day and r.symbol == symbol and
            max(r.available_at, r.published_at) <= cutoff]
    if not rows:
        return None
    latest = max(r.published_at for r in rows)
    current = {r for r in rows if r.published_at == latest}
    if len(current) != 1:
        raise ValueError("Ambiguous stock loan publication")
    return current.pop()


@dataclass(frozen=True)
class Scenario:
    name: str
    half_bp: Decimal
    impact_bp: Decimal
    adv_limit: Decimal
    debit: Decimal
    shares: int | None = None
    annual: Decimal | None = None

    def __post_init__(self):
        for k in ("half_bp", "impact_bp", "adv_limit", "debit"):
            object.__setattr__(self, k, price(getattr(self, k), allow_zero=True))
        if not 0 < self.adv_limit <= 1 or self.half_bp + self.impact_bp >= 10000:
            raise ValueError("Invalid size or cost assumption")
        if self.shares is not None and (type(self.shares) is not int or self.shares < 0):
            raise ValueError("Invalid assumed locate")
        if self.annual is not None:
            object.__setattr__(self, "annual", price(self.annual, allow_zero=True))


SCENARIOS = (
    Scenario("dated", 3, 100, ".02", ".06"),
    Scenario("loose", 1, 50, ".04", ".03", 2_000_000, ".005"),
    Scenario("central", 3, 100, ".02", ".06", 500_000, ".03"),
    Scenario("scarce", 3, 100, ".02", ".06", 25_000, ".03"),
    Scenario("tight", 6, 200, ".005", ".10", 100_000, ".30"),
)


@dataclass(frozen=True)
class Leg:
    symbol: str
    decision: Decimal
    adv: Decimal
    weight: Decimal


def freeze(history):
    """The only inputs to the strategy are trailing observations through the decision."""
    if len(history) != 2:
        raise ValueError("Two distinct symbols required")
    ranks, dates = [], None
    for symbol, bars in history.items():
        identifier(symbol)
        days = tuple(b.price_date for b in bars)
        if (len(days) != 20 or tuple(sorted(set(days))) != days or (dates and days != dates)
                or any(b.split_factor != 1 or b.volume == 0 for b in bars)):
            raise ValueError("Expected 20 aligned liquid sessions in the same share units")
        dates = days
        ranks.append((bars[-1].close/bars[-6].close, symbol, bars[-1].close,
                      D(sum(b.volume for b in bars))/20))
    return tuple(Leg(s, px, adv, w) for (_, s, px, adv), w in zip(sorted(ranks), WEIGHTS, strict=True))


def _route(leg, capital, raw_open, case, locate):
    """Limit routed shares at the decision. Only the execution price uses the next open."""
    short = leg.weight < 0
    side = -1 if short else 1
    desired = int(capital*abs(leg.weight)/leg.decision)
    if not desired:
        raise ValueError("Capital too small to represent both legs")
    allowed = desired
    missing = []
    if short:
        if locate is None or locate.shares is None:
            missing.append("quantity")
        if locate is None or locate.annual is None:
            missing.append("rate")
        allowed = 0 if missing else min(desired, locate.shares)
    limit = int(leg.adv*case.adv_limit)
    size = min(allowed, limit)
    spread = raw_open*case.half_bp/10000
    impact = raw_open*case.impact_bp*(size/leg.adv).sqrt()/10000
    # Both sides round away from the raw open to a whole cent.
    tick_cost = (spread+impact).quantize(CENT, rounding=ROUND_CEILING) if size else ZERO
    if short and tick_cost >= raw_open:
        raise ValueError("Cannot represent a positive sell price in whole cents")
    execution = price(raw_open+side*tick_cost)
    return dict(target=side*desired, routed=side*size, modeled_open=execution, raw_open=raw_open,
                adv=leg.adv, limit=limit, missing="+".join(missing), loan_blocked=desired-allowed,
                volume_blocked=allowed-size, half=spread, impact_per_share=impact)


def _trial(days, closes, opens, legs, capital, case, locate):
    day, entry, end = days
    policy = Policy(initial=".5", maintenance=".25", debit_rate=case.debit,
                    borrow_rate=locate.annual if locate and locate.annual is not None else ZERO,
                    per_share=".01", minimum="1")
    routes, orders = {}, []
    for leg in legs:
        s = leg.symbol
        r = routes[s] = _route(leg, capital, opens[s], case, locate)
        if q := r["routed"]:
            orders.append(OrderEvent(s, "frozen", s, pd.Timestamp(day, tz="UTC"),
                                     "MKT", abs(q), "BUY" if q > 0 else "SELL"))
    limits = {legs[1].symbol: locate.shares} if locate and locate.shares is not None else {}
    sessions = (Session(day, {}, closes[0], limits),
                Session(entry, {s: r["modeled_open"] for s, r in routes.items()}, closes[1], limits,
                        {s: r["limit"] for s, r in routes.items()}),
                Session(end, {}, closes[2], limits))
    book = replay_equities(sessions, orders, capital=capital, policy=policy)
    reconcile_equities(book, sessions, orders, capital=capital, policy=policy)
    if book[0].fills or any(b.working for b in book[1:]) or book[-1].fills:
        raise ValueError("Unexpected execution outside the single opening")
    fills = {f.order.symbol: f for f in book[1].fills}
    reasons = {u.order.symbol: u.reason for b in book for u in b.updates if u.reason}
    gross = paper = ZERO
    for s, r in routes.items():
        fill = fills.get(s)
        q = 0 if fill is None else fill.signed
        target, decision, mark = r["target"], closes[0][s], closes[2][s]
        gross += abs(target)*decision
        paper += target*(mark-decision)
        cost = (fill.price-r["raw_open"])*q if fill else ZERO
        # Quantize one component only at sub-cent precision. The exact remainder
        # is the cost of the adverse tick on the full executed quantity.
        impact = (abs(q)*r["impact_per_share"]).quantize(D("1e-12"))
        spread = abs(q)*r["half"]
        r.update(decision=decision, mark=mark, filled=q, execution=fill.price if fill else None,
                 rejection=reasons.get(s, ""), fill_ratio=abs(D(q)/target),
                 delay=q*(r["raw_open"]-decision), spread=spread,
                 impact=impact, rounding=cost-impact-spread, opportunity=(target-q)*(mark-decision),
                 commissions=fill.fee if fill else ZERO)
    costs = {k: sum(r[k] for r in routes.values()) for k in COSTS[:-2]}
    costs.update(borrow=sum(b.borrow_fee for b in book), interest=sum(b.interest for b in book))
    pnl = book[-1].balance.nav - capital
    shortfall = paper-pnl
    if sum(costs.values()) != shortfall:
        raise ValueError("Implementation shortfall does not reconcile")
    friction = shortfall-costs["delay"]-costs["opportunity"]
    account = dict(paper_pnl=paper, pnl=pnl, shortfall=shortfall, intended_gross=gross,
                   friction_bp=10000*friction/gross, shortfall_bp=10000*shortfall/gross,
                   min_fill=min(r["fill_ratio"] for r in routes.values()),
                   liquidation=any(b.liquidating for b in book), **costs)
    ledger = [dict(day=b.day, cash=b.balance.cash, nav=b.balance.nav, debit=b.balance.debit,
                   short=b.balance.short_value, interest=b.interest, borrow=b.borrow_fee,
                   commissions=b.commissions, positions=canonical(dict(b.positions))) for b in book]
    return account, routes, ledger


def _ladder(group):
    """Stop at the first breach, even when much larger orders look cheap after clipping."""
    last, breach = None, None
    for size, row in group.iterrows():
        if not row.passed:
            breach = int(size)
            break
        last = int(size)
    return dict(last_passing=last, first_breach=breach)


def _windows():
    import exchange_calendars as xc

    cal = xc.get_calendar("XNYS", start="2018-11-01", end="2019-12-31")
    days = list(cal.sessions.date)
    for month in range(1, 13):
        i = next(i for i, d in enumerate(days) if d.year == 2019 and d.month == month)
        yield days[i-19:i+3], cal.session_close(pd.Timestamp(days[i]))


def synthetic():
    """An artificial two-asset calendar. No fitted inputs or future volume forecasts."""
    quotes = {"AAA": {}, "BBB": {}}
    for i, day in enumerate(sorted({d for days, _ in _windows() for d in days})):
        for k, s in enumerate(quotes):
            cents = 5000+2000*k+(2*k-1)*(i%23)*7
            op = D(cents+(i%3-1)*4)*CENT
            cl = D(cents)*CENT
            quotes[s][day] = DailyBar(day, op, max(op, cl), min(op, cl), cl,
                                      3_000_000 + k*1_000_000 + (i%9)*100_000)
    return quotes


def _run(bars, offers):
    plans, accounts, orders, ledger = {}, {}, {}, {}
    for window, close in _windows():
        day, entry, end = window[-3:]
        if any(not set(window) <= rows.keys() for rows in bars.values()):
            raise ValueError("Incomplete fixed sample")
        legs = freeze({s: [rows[d] for d in window[:-2]] for s, rows in bars.items()})
        if any(rows[d].has_action or rows[d].volume == 0 for rows in bars.values() for d in (entry, end)):
            raise ValueError("Cannot certify the action-free, liquid evaluation window")
        closes = [{s: dollars(rows[d].close) for s, rows in bars.items()} for d in (day, entry, end)]
        opens = {s: dollars(rows[entry].open) for s, rows in bars.items()}
        for leg in legs:
            plans[day, leg.symbol] = dict(close=close, decision=leg.decision, adv=leg.adv,
                                          weight=leg.weight, entry=entry, mark=end)
        short = legs[1].symbol
        for case in SCENARIOS:
            locate = (visible(offers, day, short, close) if case.name == "dated" else
                      Locate(day, short, close, close, case.shares, case.annual))
            for capital in GRID:
                key = (case.name, capital, day)
                row, routes, book = _trial((day, entry, end), closes, opens, legs, capital, case, locate)
                accounts[key] = row
                for s, route in routes.items():
                    quote = asdict(locate) if locate and s == short else {}
                    if quote.get("shares") is not None:
                        quote["shares"] = str(quote["shares"])
                    orders[*key, s] = dict(**route, **{"loan_"+k: v for k, v in quote.items()})
                for b in book:
                    ledger[*key, b.pop("day")] = b

    def frame(rows, label=None):
        index = ["scenario", "capital", "decision_day"] + ([label] if label else [])
        df = pd.DataFrame.from_dict(rows, orient="index")
        df.index.names = index
        return df

    plan = pd.DataFrame.from_dict(plans, orient="index").rename_axis(["day", "symbol"])
    trials = frame(accounts)
    trades = frame(orders, "symbol")
    frontier = trials.groupby(level=["scenario", "capital"]).agg(
        worst_fill=("min_fill", "min"), worst_friction_bp=("friction_bp", "max"),
        liquidations=("liquidation", "sum"))
    for name in ("volume_blocked", "loan_blocked"):
        frontier[name] = trades[name].groupby(level=["scenario", "capital"]).sum()
    frontier["rejected"] = trades.rejection.ne("").groupby(level=["scenario", "capital"]).sum()
    frontier["passed"] = ((frontier.worst_fill >= MIN_FILL) & (frontier.worst_friction_bp <= MAX_BPS)
                          & (frontier.liquidations == 0))
    ladder = {case.name: _ladder(frontier.loc[case.name]) for case in SCENARIOS}
    missing = trades.loc["dated"].missing.ne("")
    if missing.any():
        ladder["dated"] = dict(last_passing=None, first_breach=None)
        frontier["passed"] = frontier.passed.astype("boolean")
        frontier.loc["dated", "passed"] = pd.NA
    bounds = [ladder[s.name]["last_passing"] for s in SCENARIOS if s.name != "dated"]
    settings = dict(rule=RULE, weights=list(map(str, WEIGHTS)), sizes=GRID,
                    scenarios=[{k: str(v) if isinstance(v, D) else v for k, v in asdict(s).items()}
                               for s in SCENARIOS], min_fill=str(MIN_FILL), max_friction_bp=str(MAX_BPS))
    info = dict(settings=settings, frozen_sha256=digest([settings, plan.to_csv()]), capacity=ladder,
                dated_missing_days=int(missing.groupby(level="decision_day").any().sum()),
                scenario_envelope=None if None in bounds else [min(bounds), max(bounds)],
                reconciled_accounts=len(trials), visible_orders_sha256=digest(trades.to_csv()))
    return info, dict(plan=plan, accounts=trials, orders=trades, ledger=frame(ledger, "day"),
                      frontier=frontier)


def capacity_study(snapshot=None, symbols=None, *, offers=()):
    """Run the predeclared fixed rule. Unknown loan terms suppress short entries."""
    with localcontext() as ctx:
        ctx.prec = 64
        source = dict(kind="synthetic")
        if snapshot is None:
            if symbols is not None:
                raise ValueError("Symbols require a snapshot")
            bars = synthetic()
        else:
            if not symbols or len(set(symbols)) != 2 or len(symbols) != 2:
                raise ValueError("Specify two distinct symbols")
            path = Path(snapshot)
            manifest = checksum(path/"manifest.json")
            _, prices = read_complete_snapshot(path)
            if manifest != checksum(path/"manifest.json") or not set(symbols) <= prices.keys():
                raise ValueError("Snapshot changed or missing requested symbols")
            source = dict(kind="offline_snapshot", manifest_sha256=manifest)
            bars = {s: prices[s] for s in sorted(symbols)}
        summary, tables = _run(bars, tuple(offers))
        summary.update(schema="capacity.v1", source=source, revision=revision())
        return summary, tables
