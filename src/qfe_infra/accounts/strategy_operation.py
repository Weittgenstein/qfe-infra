"""Phase 27. Paired shocks, account reconciliation and close-time operating risk."""
from dataclasses import replace
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from ..experiments.archive import checksum, digest, revision
from ..paper.reference import read_complete_snapshot
from ..risk.optimizer import Limits, optimize
from . import operating_risk as risk, sleeves
from .common import CENT, check
from .equity import Session

SCENARIOS = ("base", "shock", "outage", "combined")
EVENTS = (31, 36)
RULES = ("fixed", "risk_budget")
SEEDS = tuple(range(2701, 2709))
NORMAL, REDUCED = 4500, 2500
RIDGE = 1e-8


def _alert(sessions, row):
    return risk.observe(sessions, row.books, row.net, plan_rejected=bool(row.plan and row.plan.rejection))


def _matrix(ctx, sessions):
    cov = risk.covariance(sessions)
    if cov is None or tuple(cov.index) != ctx.symbols or sessions[-1].day.isoformat() != ctx.day:
        raise ValueError("Incomplete or misaligned decision history")
    # Duplicate picks represent one economic exposure. Add the tiny ridge only to solve.
    return cov.to_numpy()[np.ix_(ctx.picks, ctx.picks)]


def _weights(matrix):
    cov = matrix + RIDGE*np.eye(3)
    frame = pd.DataFrame(cov, index=sleeves.NAMES, columns=sleeves.NAMES)
    solution = optimize(frame, method="risk_parity", limits=Limits(max_weight=.45))
    w = solution.to_numpy()
    if (not solution.index.equals(frame.index) or not np.isfinite(w).all()
            or abs(w.sum()-1) > 1e-9 or min(w) < .1-1e-9 or max(w) > .45+1e-9):
        raise ValueError("Invalid risk budgets")
    # The three vertices are permutations of (.10, .45, .45). Check every feasible
    # direction via the gradient of log(volatility / geometric mean weight).
    gradient = cov @ w / (w @ cov @ w) - 1/(3*w)
    vertices = .45 - .35*np.eye(3)
    if ((vertices-w) @ gradient).min() < -2e-5:
        raise ValueError("Unverified constrained risk budgets")
    return sleeves.split(10000, [round(v*10**10) for v in w])


def _exposure(matrix, weights, alerted):
    w = np.array(weights)/10000
    vol = float(np.sqrt(w @ matrix @ w))
    limit = REDUCED if alerted else NORMAL
    return min(limit, floor(10000*risk.VOLATILITY/vol)) if vol else limit


def _risk_load(matrix, values):
    product = values*(matrix @ values)
    v = float(np.sqrt(max(0., product.sum())))
    return v, tuple(map(float, product/v)) if v else (0.,)*3


def budget_plan(ctx, sessions, closed, policy):
    """Only the prior five finalized reports may trigger defensive allocation."""
    if len(closed) != 5 or tuple(r.net.day for r in closed) != tuple(s.day for s in sessions[-6:-1]):
        raise ValueError("Missing finalized statements")
    matrix = _matrix(ctx, sessions)
    try:
        weights = _weights(matrix)
    except ValueError:
        return sleeves.Plan(ctx, "risk_budget", (), (), "infeasible")
    recent = any(_alert(sessions[:i-6], r).alarm for i, r in enumerate(closed, 1))
    exposure = _exposure(matrix, weights, recent)
    plan = sleeves._targets(ctx, "risk_budget", weights, exposure, policy)
    # Lot truncation can increase variance when positions hedge each other.
    actual = _notionals(plan)
    if not plan.rejection and _risk_load(matrix, actual)[0] > risk.VOLATILITY + 1e-12:
        return replace(plan, rejection="volatility_limit")
    return plan


def _notionals(plan):
    c = plan.context
    return np.array([np.dot(lots, c.prices)/c.nav for lots in plan.targets])


def scenario(sessions, case):
    """The same dates and multipliers apply to both rules, regardless of their positions."""
    if case not in SCENARIOS or len(sessions) < EVENTS[-1]+5:
        raise ValueError("Expected a complete stress calendar")
    tape = []
    scale = Decimal(1)
    for i, session in enumerate(sessions):
        if i in EVENTS and case in ("shock", "combined"):
            scale *= Decimal(".90")

        def prices(marks):
            return {s: (p*scale).quantize(CENT, ROUND_HALF_UP) for s, p in marks.items()}

        block = i in EVENTS and case in ("outage", "combined")
        tape.append(replace(session, opens={} if block else prices(session.opens),
                            closes=prices(session.closes)))
    return tuple(tape)


def _archive(snapshot):
    from ..datasets.calendar import expected_sessions
    path = Path(snapshot)
    pin = checksum(path/"manifest.json")
    dates, all_bars = read_complete_snapshot(path)
    names = ("AMD", "AMZN")
    days = [d for d in dates if d.year == 2018]
    if (pin != checksum(path/"manifest.json") or not set(names) <= all_bars.keys()
            or set(days) != expected_sessions("XNYS", date(2018, 1, 1), date(2018, 12, 31))):
        raise ValueError("Expected unchanged complete 2018 AMD and AMZN history")
    result = []
    for day in days:
        rows = [all_bars[s][day] for s in names]
        if any(r.volume <= 0 or r.div_cash or r.split_factor != 1 for r in rows):
            raise ValueError("Require tradable action-free history")
        result.append(Session(day, dict(zip(names, (r.open for r in rows), strict=True)),
                              dict(zip(names, (r.close for r in rows), strict=True))))
    return pin, tuple(result)


def _account(tape, rule):
    run = sleeves.replay(tape, lambda ctx: rule)
    alerts, daily, books, decisions = [], [], [], []
    previous = peak = sleeves.CAPITAL*100
    for i, row in enumerate(run.ledger):
        prefix = tape[max(0, i-risk.WINDOW):i+1]
        observation = _alert(prefix, row)
        day = row.net.day.isoformat()
        nav = int(row.net.balance.nav*100)
        peak = max(peak, nav)
        check(sum(b.pnl for b in row.books) == nav-previous, "net daily P&L")
        prior = run.ledger[i-1].plan if i else None
        missed = 0
        for j, b in enumerate(row.books):
            short = (sum(abs(x-y) for x, y in zip(prior.targets[j], b.positions, strict=True))
                     if prior and not prior.rejection else 0)
            missed += short
            books.append(dict(day=day, book=b.name, cash=b.cash, nav=b.nav, transfer=b.transfer,
                              pnl=b.pnl, fees=b.fees, positions=b.positions, internal=b.internal,
                              external=b.external, missed=short, daily_return=observation.book_returns[j],
                              exposure=observation.exposures[j],
                              contribution=None if observation.contributions is None else
                              observation.contributions[j]))
        if missed:
            check("missing_open" in observation.flags or "order_failure" in observation.flags,
                  "unexplained target miss")
        daily.append(dict(day=day, nav=nav, cash=int(row.net.balance.cash*100), pnl=nav-previous,
                          drawdown=1-nav/peak, missed=missed, daily_return=observation.net_return,
                          annualized_volatility=observation.volatility, alarm=observation.alarm,
                          **{key: key in observation.flags for key in risk.FLAGS}))
        if row.plan:
            plan = row.plan
            ctx = plan.context
            matrix = _matrix(ctx, prefix)
            recent = any(o.alarm for o in alerts[-5:])
            rec = dict(day=day, recent_alarm=recent, reason=plan.rejection, weights=plan.weights,
                       picks=tuple(ctx.symbols[j] for j in ctx.picks), targets=plan.targets)
            if plan.weights:
                bp = NORMAL if rule == "fixed" else _exposure(matrix, plan.weights, recent)
                vol, component = _risk_load(matrix, _notionals(plan))
                check(all(lots[pick] == ctx.nav*w*bp//(10**8*ctx.prices[pick])
                          for lots, pick, w in zip(plan.targets, ctx.picks, plan.weights, strict=True)),
                      "target exposure")
                rec.update(request_bp=bp, target_volatility=vol, contributions=component,
                           max_share_error=max(abs(c/vol-1/3) for c in component) if vol else None)
            decisions.append(rec)
        alerts.append(observation)
        previous = nav
    total = sleeves.metrics(run)
    stats = dict(nav=total["nav"], fees=total["fees"], pending=total["pending"], crossed=total["crossed"],
                 rejected=total["rejected"], unfilled=total["unfilled"], pnl=previous-sleeves.CAPITAL*100,
                 missed=sum(d["missed"] for d in daily), worst_drawdown=max(d["drawdown"] for d in daily),
                 reduced=sum(0 < d.get("request_bp", 0) < NORMAL for d in decisions),
                 alarm_days=sum(o.alarm for o in alerts),
                 **{key: sum(key in o.flags for o in alerts) for key in risk.FLAGS},
                 **{name: int(data["pnl"]) for name, data in total["books"].items()})
    check(sum(stats[name] for name in sleeves.NAMES) == stats["pnl"], "path P&L")
    return stats, daily, books, decisions, sleeves.journal(run)


def _events(case, days, control):
    """Class-specific detection, with overlapping base alarms retained for comparison."""
    for label, keys, enabled in (
            ("loss", ("net_loss", "book_loss"), case in ("shock", "combined")),
            ("execution", ("missing_open", "order_failure"), case in ("outage", "combined"))):
        if not enabled:
            continue
        for pos in EVENTS:
            delay = next((j for j in range(5) if any(days[pos+j][key] for key in keys)), None)
            yield dict(day=days[pos]["day"], kind=label, delay=delay, detected=delay is not None,
                       base_same_day=any(control[pos][key] for key in keys),
                       missed_shares=days[pos]["missed"], event_pnl=days[pos]["pnl"])


def _tape_digest(tape):
    return digest([[str(s.day), sorted((k, str(p)) for k, p in s.opens.items()),
                    sorted((k, str(p)) for k, p in s.closes.items())] for s in tape])


def operation_study(snapshot=None):
    """Run all matched cases on the synthetic suite or one offline historical input."""
    if snapshot is None:
        inputs = [(str(s), sleeves.synthetic(s)) for s in SEEDS]
        source = dict(kind="synthetic", seeds=SEEDS)
    else:
        pin, tape = _archive(snapshot)
        inputs = [("2018", tape)]
        source = dict(kind="offline_snapshot", manifest_sha256=pin, symbols=["AMD", "AMZN"])
    tables = {name: [] for name in ("accounts", "daily", "books", "decisions", "events", "pairs")}
    journals = {}
    for path, base in inputs:
        control = {}
        for case in SCENARIOS:
            tape = scenario(base, case)
            pin = _tape_digest(tape)
            matched = []
            for rule in RULES:
                totals, daily, books, choices, journal = _account(tape, rule)
                if case == "base":
                    control[rule] = daily
                if path == inputs[0][0]:
                    journals[f"{case}_{rule}"] = journal
                key = dict(path=path, scenario=case, rule=rule)
                events = list(_events(case, daily, control[rule]))
                for name, rows in (("accounts", [dict(totals, tape_sha256=pin)]), ("daily", daily),
                                   ("books", books), ("decisions", choices), ("events", events)):
                    tables[name].extend(dict(key, **r) for r in rows)
                matched.append(totals)
            delta = {k: matched[1][k]-matched[0][k] for k in matched[0]}
            tables["pairs"].append(dict(path=path, scenario=case, **delta))
    keys = ["path", "scenario", "rule"]
    extra = dict(daily=["day"], books=["day", "book"], decisions=["day"], events=["day", "kind"])
    frames = {name: pd.DataFrame(rows).set_index(keys[:2] if name == "pairs" else keys+extra.get(name, []))
              for name, rows in tables.items()}
    settings = dict(normal=NORMAL, reduced=REDUCED, commission_per_share=str(sleeves.FEES.per_share),
                    minimum=str(sleeves.FEES.minimum), window=risk.WINDOW, min_history=risk.MINIMUM,
                    loss=risk.NET_LOSS, sleeve_loss=risk.BOOK_LOSS, vol_limit=risk.VOLATILITY,
                    annualization=252, shrinkage=.2, ridge=RIDGE, shock_factor=.9, events=EVENTS,
                    capital_cents=sleeves.CAPITAL*100, scenarios=SCENARIOS, rules=RULES)
    summary = dict(schema="strategy_operation.v1", source=source, settings=settings,
                   settings_sha256=digest(settings), revision=revision(), scipy=scipy.__version__,
                   reconciled=len(frames["accounts"]), symbols=sorted(inputs[0][1][0].closes),
                   journal_path=inputs[0][0], journals=journals)
    return summary, frames
