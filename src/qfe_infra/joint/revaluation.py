"""18B. European positions and delayed stock hedges on a physical scenario path."""
from dataclasses import dataclass
from datetime import date
from math import exp, expm1

import numpy as np
import pandas as pd

from ..datasets.models import session_date
from ..derivatives import EuropeanOption, black_scholes, greeks
from ..numeric import finite_real as _real
from ..stochastic import GBM, brownian_increments


@dataclass(frozen=True)
class Leg:
    expiry: date
    strike: float
    kind: str
    contracts: int
    multiplier: int = 100

    def __post_init__(self):
        session_date(self.expiry)
        EuropeanOption(kind=self.kind, strike=self.strike, maturity=0.)
        if type(self.contracts) is not int or not self.contracts or type(self.multiplier) is not int or self.multiplier < 1:
            raise ValueError("Invalid contract count or multiplier")


def physical_paths(model, dates, *, paths, seed):
    """One underlying, stochastic scenario short rate and implied volatility level."""
    if model.measure != "P" or model.volatility <= 0:
        raise ValueError("Positive-volatility P model required")
    calendar = tuple(session_date(day) for day in dates)
    if len(calendar) < 2 or calendar != tuple(sorted(set(calendar))):
        raise ValueError("Required increasing scenario dates")
    times = np.array([(d-calendar[0]).days/365 for d in calendar])
    grid = np.r_[0., np.column_stack([times[:-1]+.75*np.diff(times), times[1:]]).ravel()]
    dw = brownian_increments(grid, paths=paths, seed=seed,
                             correlation=[[1, .1, -.6], [.1, 1, 0], [-.6, 0, 1]])
    spot = model.paths(grid, dw[:, :, 0])
    shocks = np.cumsum(dw, axis=1)[:, 1::2]
    for i in range(paths):
        yield pd.DataFrame(dict(open=np.r_[model.spot, spot[i, 1::2]], close=spot[i, ::2],
                                rate=np.r_[.03, .03+.02*shocks[i, :, 1]],
                                vol=np.r_[.22, .22*np.exp(.8*shocks[i, :, 2])]),
                           index=pd.Index(calendar, name="day"))


def _mark(leg, day, spot, rate, vol):
    t = (leg.expiry-day).days/365
    if t <= 0:
        return 0., 0.
    # Scenario zero yield and implied volatility term structures, flat across strikes.
    model = GBM(spot=spot, measure="Q", drift=rate*(1+.15*t), volatility=vol*np.sqrt(1+.2*t))
    option = EuropeanOption(kind=leg.kind, strike=leg.strike, maturity=t)
    delta = greeks(model, option).delta if vol else option.sign*float(
        option.sign*(spot-leg.strike*exp(-model.rate*t)) > 0)
    return black_scholes(model, option), delta


def revalue(path, legs, *, capital=100000., hedge=True, stock_bps=2., contract_fee=.65):
    """Book at the initial mark, hedge at subsequent opens, deliver stock at expiry closes."""
    legs = tuple(legs)
    capital, stock_bps, contract_fee = (_real(x, "account input") for x in (capital, stock_bps, contract_fee))
    dates = tuple(session_date(d) for d in path.index)
    if (not legs or not dates or dates != tuple(sorted(set(dates))) or capital <= 0
            or min(stock_bps, contract_fee) < 0 or type(hedge) is not bool
            or any(leg.expiry <= dates[0] or leg.expiry <= dates[-1] and leg.expiry not in dates for leg in legs)):
        raise ValueError("Invalid scenario account or missing expiry")
    marks = path[["open", "close", "rate", "vol"]].to_numpy(dtype=float)
    if not np.isfinite(marks).all() or marks[:, :2].min() <= 0 or marks[:, 3].min() < 0:
        raise ValueError("Invalid P scenario")
    cash, shares, target, last_mark = capital, 0., 0., 0.
    rows, positions = [], []
    for i, (day, (opening, spot, rate, vol)) in enumerate(zip(dates, marks)):
        trade = target-shares if i and hedge else 0.
        commission = abs(trade)*opening*stock_bps/10000
        funding = 0.
        if i:
            accrual = marks[i-1, 2]*(day-dates[i-1]).days/365
            overnight = cash*expm1(.75*accrual)
            cash += overnight-trade*opening-commission
            intraday = cash*expm1(.25*accrual)
            cash += intraday
            funding = overnight+intraday
        shares += trade
        value = delta = delivery = strike_cash = intrinsic = fees = 0.
        for key, leg in enumerate(legs):
            if day > leg.expiry:
                continue
            units = leg.contracts*leg.multiplier
            price, sensitivity = _mark(leg, day, spot, rate, vol)
            value += units*price
            delta += units*sensitivity
            sign = 1 if leg.kind == "call" else -1
            exercise = day == leg.expiry and sign*(spot-leg.strike) > 0
            delivered = sign*units if exercise else 0
            delivery += delivered
            strike_cash -= delivered*leg.strike
            if day == leg.expiry:
                intrinsic += units*max(sign*(spot-leg.strike), 0.)
            if not i or exercise:
                fees += abs(leg.contracts)*contract_fee
            positions.append(dict(day=day, leg=key, price=price, delta=sensitivity, units=units,
                                  exercise=exercise, delivery=delivered, strike_cash=-delivered*leg.strike))
        premium = -value if not i else 0.
        cash += strike_cash + premium - fees
        shares += delivery
        target = -delta if hedge else shares
        nav = cash+shares*spot+value
        # Independent mark-to-market attribution uses intrinsic value, no delivery cash.
        stock_pnl = (rows[-1]["shares"]*(spot-marks[i-1, 1])+trade*(spot-opening)) if i else 0.
        option_pnl = value+intrinsic-last_mark if i else 0.
        last_mark = value
        rows.append(dict(day=day, open=opening, close=spot, rate=rate, vol=vol, trade=trade,
                         commission=commission, premium=premium, strike_cash=strike_cash,
                         delivery=delivery, funding=funding, contract_fees=fees,
                         target=target, cash=cash, shares=shares, option_value=value, nav=nav,
                         stock_pnl=stock_pnl, option_pnl=option_pnl))
    frame = pd.DataFrame(rows).set_index("day")
    flow = frame.funding-frame.commission-frame.contract_fees
    frame["reconstructed"] = capital+(flow+frame.stock_pnl+frame.option_pnl).cumsum()
    audit = np.column_stack([
        frame.nav-frame.reconstructed, frame.shares-(frame.trade+frame.delivery).cumsum(),
        frame.cash-capital-(flow+frame.premium+frame.strike_cash-frame.trade*frame.open).cumsum()])
    if not np.isfinite(audit).all() or np.max(abs(audit)) > 1e-7:
        raise ArithmeticError("Scenario ledger mismatch")
    return frame, pd.DataFrame(positions).set_index(["day", "leg"])
