"""Dated synthetic inputs and offline reports for joint P/Q experiments."""
from dataclasses import asdict
from datetime import timedelta

import numpy as np
import pandas as pd

from ..datasets.macro import Observation
from ..derivatives import DiscountCurve, EuropeanOption, ParRate, black_scholes
from ..stochastic import GBM
from .premia import ListedOption, realized_variance, term_premium, variance_premium

CUTOFF = pd.Timestamp("2024-01-02T21:00:00Z")


def _fact(series, stamp, value, unit):
    return Observation(series, stamp.date(), value, unit, stamp, stamp, stamp, "first", "synthetic")


def _curve(rates):
    quotes = []
    for i, rate in enumerate(rates, 1):
        day = CUTOFF.date()+timedelta(days=30*i)
        t = 30*i/365
        quotes.append(ParRate(payments=(day,), rate=np.expm1(rate*t)/t, observed_at=CUTOFF,
                              published_at=CUTOFF, available_at=CUTOFF, revision="first"))
    return DiscountCurve(as_of=CUTOFF, quotes=tuple(quotes))


def variance_inputs(nodes=401):
    curve = _curve([.03])
    expiry = curve.dates[1]
    times = pd.date_range(end=CUTOFF+timedelta(days=30), periods=211, freq="D")
    rng = np.random.default_rng(1801)
    changes = (.04-.18**2/2)/365+.18*rng.normal(size=210)/np.sqrt(365)
    log_prices = np.r_[0., changes.cumsum()]
    prices = 100*np.exp(log_prices-log_prices[180])
    spots = [_fact("DEMO", t, price, "USD") for t, price in zip(times, prices)]
    quotes = []
    model = GBM(spot=100., drift=.03, volatility=.22, measure="Q")
    f = 100/curve.factors[1]
    for k in f*np.exp(np.linspace(-.35, .35, nodes)):
        for kind in (("call", "put") if k == f else ("put",) if k < f else ("call",)):
            option = EuropeanOption(kind=kind, maturity=30/365, strike=k)
            quotes.append(ListedOption(symbol="DEMO", observed_at=CUTOFF, published_at=CUTOFF,
                                       available_at=CUTOFF, expiry=expiry, strike=k, kind=kind,
                                       premium=black_scholes(model, option), revision="first"))
    return curve, dict(symbol="DEMO", calendar=times.date, spots=spots, quotes=quotes)


def rate_inputs():
    rng = np.random.default_rng(1802)
    rate = .03
    rows = []
    for stamp in pd.date_range(end=CUTOFF, periods=61, freq="30D"):
        activity = rng.normal()
        rows.extend([_fact("short", stamp, rate, "decimal annual cc"),
                     _fact("activity", stamp, activity, "index")])
        current = rate
        rate = .006+.8*rate+.002*activity+.002*rng.normal()
    rows.append(_fact("survey_next", CUTOFF, current+.0005, "decimal annual cc"))
    return _curve(np.linspace(current, .04, 12)), rows


def premia_study():
    curve, args = variance_inputs()
    v, quotes = variance_premium(curve, **args)
    mature = CUTOFF+timedelta(days=30)
    rv = realized_variance(v, args["spots"], as_of=mature)
    if abs(v.risk_neutral-.22**2) > 1e-5:
        raise ArithmeticError("Flat-volatility strip failed")
    rates, facts = rate_inputs()
    term, path, training = term_premium(rates, facts)
    summary = dict(kind="synthetic", as_of=CUTOFF.isoformat(), day_count="ACT/365F",
                   numeraire="USD money market", variance=dict(
                       symbol=v.symbol, expiry=str(v.dates[-1]), calendar="daily", seed=1801,
                       physical=v.physical, physical_se=v.physical_se, risk_neutral=v.risk_neutral,
                       premium=v.premium, flat_vol_error=v.risk_neutral-.22**2,
                       realized=rv, scored_at=mature.isoformat(), discount=v.discounts[-1]),
                   term=dict(seed=1802, step_days=30, activity_decay=.8, **term))
    return summary, dict(options=pd.DataFrame(map(asdict, quotes)).set_index(["strike", "kind"]),
                         fixings=pd.DataFrame(map(asdict, args["spots"])).set_index("period"),
                         curve=pd.DataFrame(map(asdict, rates.quotes)).set_index("payments"),
                         term=path, training=training)


def scenario_study():
    from .revaluation import Leg, physical_paths, revalue
    days = [CUTOFF.date()+timedelta(days=j) for j in range(32)]
    legs = [Leg(days[15], 100., "put", 1), Leg(days[30], 102., "call", -2)]
    model = GBM(spot=100., drift=.06, volatility=.18, measure="P")
    ledgers, positions, outcomes = {}, {}, []
    for i, path in enumerate(physical_paths(model, days, paths=256, seed=1803)):
        for hedge in (False, True):
            ledger, marks = revalue(path, legs, hedge=hedge)
            ledgers[i, hedge] = ledger
            if not hedge:
                positions[i] = marks
            outcomes.append(dict(path=i, hedge=hedge, pnl=ledger.nav.iloc[-1]-100000.,
                                 costs=ledger.commission.sum()+ledger.contract_fees.sum(),
                                 funding=ledger.funding.sum(), tail_shares=ledger.shares.iloc[-1],
                                 error=(ledger.nav-ledger.reconstructed).abs().max()))
    outcomes = pd.DataFrame(outcomes).set_index(["path", "hedge"])
    stats = {}
    for hedge, frame in outcomes.groupby(level="hedge"):
        tail = frame.pnl.quantile(.05)
        stats["hedged" if hedge else "unhedged"] = dict(
            mean_pnl=frame.pnl.mean(), mean_cost=frame.costs.mean(), std_pnl=frame.pnl.std(),
            mean_se=frame.pnl.sem(), p05=tail, tail_mean=frame.pnl[frame.pnl <= tail].mean())
    summary = dict(kind="synthetic", paths=256, seed=1803, physical=asdict(model),
                   contracts=[dict(asdict(leg), expiry=str(leg.expiry)) for leg in legs],
                   capital=100000., stock_bps=2., contract_fee=.65, max_nav_error=outcomes.error.max(),
                   numeraire="USD money market", day_count="ACT/365F", outcomes=stats)
    return summary, dict(ledger=pd.concat(ledgers, names=["path", "hedge", "day"]),
                         marks=pd.concat(positions, names=["path", "day", "leg"]), outcomes=outcomes)
