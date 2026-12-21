"""Debt maturity schedules and adjusted present value under deterministic financing terms."""
from dataclasses import dataclass
from math import fsum, isclose

import numpy as np
import pandas as pd

from ..datasets.models import instant
from .valuation import _fraction, _nonnegative, _path, _rate, _real, dcf, stable_value


def asset_cost(monthly, *, as_of, annual_cash, annual_market_premium, lags=3):
    """Estimate a proxy asset beta. The caller supplies the forward annual premium."""
    from ..econometrics import ols

    end = instant(as_of)
    if (not isinstance(monthly, pd.DataFrame) or not monthly.columns.is_unique or
            not {"asset_excess", "market_excess", "known"} <= set(monthly) or
            not isinstance(monthly.index, pd.DatetimeIndex) or str(monthly.index.tz) != "UTC"):
        raise ValueError("Expected a UTC monthly panel of excess returns with receipt dates")
    known = monthly.known.map(instant)
    data = monthly.loc[known <= end]
    if (len(data) < 24 or (known.loc[known <= end] < data.index).any() or
            not data.index.equals(pd.date_range(data.index[0].normalize(), periods=len(data),
                                                freq=pd.offsets.MonthEnd()))):
        raise ValueError("Expected at least 24 consecutive visible months")
    model = ols(data.asset_excess, data[["market_excess"]], cov="hac", lags=lags)
    interval = model.table().loc["market_excess"]
    premium = _real(annual_market_premium, "annual market risk premium")
    cash = _rate(annual_cash, "annual cash")
    beta = float(interval.coefficient)
    # Recompute the point estimate from centered products.
    a, m = [x-x.mean() for x in (data.asset_excess, data.market_excess)]
    if not isclose(beta, (a @ m)/(m @ m), rel_tol=1e-9, abs_tol=1e-11):
        raise ArithmeticError("Beta cross-check failed")
    rates = sorted(float(cash+premium*v) for v in (interval.lower, interval.upper))
    return dict(as_of=end.isoformat(), n=len(data), through=data.index[-1].isoformat(),
                beta=beta, annual_premium=beta*premium, annual_rate=_rate(cash+beta*premium, "asset rate"),
                conditional_band=rates if np.isfinite(rates).all() else None)


@dataclass(frozen=True)
class Draw:
    """Par bullet issued at year t after that year's debt service, first coupon at t+1."""
    issue: int
    maturity: int
    face: float
    fee_rate: float = 0.

    def __post_init__(self):
        if type(self.issue) is not int or type(self.maturity) is not int or not 0 <= self.issue < self.maturity:
            raise ValueError("Need integer issue and maturity dates in ascending order")
        if _nonnegative(self.face, "face") == 0:
            raise ValueError("Need a positive face amount")
        _fraction(self.fee_rate, "issuance fee")


def refinancing_apv(fcff, ebit, *, draws, debt_forwards, asset_rate, tax_rate,
                    next_nopat, ronic, growth, target_equity=None):
    """Value unlevered flows plus usable shields less fees. Terms are annual nominal decimals."""
    cash, earnings, curve = map(_path, (fcff, ebit, debt_forwards))
    n = len(cash)
    tax, rate = _fraction(tax_rate, "tax rate"), _rate(asset_rate, "asset rate")
    if len(earnings) != n or len(curve) != n or min(curve) < 0:
        raise ValueError("Expected matched annual flows and nonnegative one-year forward rates")
    discount = np.r_[1., np.cumprod(1/(1+np.array(curve)))]
    if not np.isfinite(discount).all() or discount[-1] <= 0:
        raise ArithmeticError("Invalid financing discounts")
    raised, fees, interest, due = np.zeros((4, n+1))
    loans = []
    for loan in draws:
        if not isinstance(loan, Draw) or loan.maturity > n:
            raise ValueError("All debt must mature within the plan")
        start, end = loan.issue, loan.maturity
        dates = slice(start+1, end+1)
        coupon = (discount[start]-discount[end])/discount[dates].sum()
        interest[dates] += coupon*loan.face
        raised[start] += loan.face
        fees[start] += loan.face*loan.fee_rate
        due[end] += loan.face
        loans.append(dict(issue=start, maturity=end, face=loan.face, coupon=float(coupon)))
    outstanding = np.cumsum(raised-due)
    lender = interest + due - raised
    tolerance = max(1., raised.sum())*1e-10
    if max(abs(outstanding[-1]), -min(outstanding), abs(discount @ lender)) > tolerance:
        raise ArithmeticError("Debt balance or par price mismatch")
    # The year-t deduction expires if unused. Taxable operating profit
    # is the only source of capacity, and fees receive no further deduction.
    shield = tax*np.minimum(interest, np.maximum(0., np.r_[0., earnings]))
    side = shield-fees
    terminal = stable_value(next_nopat, rate, growth, ronic)
    operations = dcf(cash, rate, terminal_value=terminal)
    apv = operations + float(discount @ side)
    equity = apv-raised[0]
    payouts = np.r_[0., cash]+side-lender
    # Recover the equity value from future equity payouts discounted
    # component by component. Opening fees are charged at time zero.
    rebuilt = (fsum(x/(1+rate)**t for t, x in enumerate(cash, 1)) + terminal/(1+rate)**n
               + discount[1:] @ (payouts[1:]-cash) - fees[0])
    if not isclose(rebuilt, equity, rel_tol=1e-10, abs_tol=tolerance):
        raise ArithmeticError("Claimant reconciliation failed")
    table = pd.DataFrame(dict(debt_issued=raised, principal_due=due, interest=interest,
                              outstanding=outstanding, fee=fees, tax_shield=shield,
                              lender=lender, equity_cash=payouts, discount=discount))
    table.index.name = "year"
    implied = None
    if target_equity is not None:
        from scipy.optimize import brentq
        price = _real(target_equity, "equity target")
        if next_nopat <= 0 or ronic <= rate or rate <= 0:
            raise ValueError("Reverse growth requires positive earnings and RONIC above a positive discount rate")

        def gap(g):
            return float(equity-price + (stable_value(next_nopat, rate, g, ronic)-terminal)/(1+rate)**n)

        bound = np.nextafter(rate, 0.)
        if gap(0.) > 0 or gap(bound) < 0:
            raise ValueError("No implied growth in the nonnegative stable range")
        implied = float(brentq(gap, 0., bound, xtol=1e-14))
        if abs(gap(implied)) > max(1., abs(price))*1e-8:
            raise ArithmeticError("Implied growth cannot reprice the target")
    report = dict(loans=loans, operations=operations, terminal_pv=terminal/(1+rate)**n,
                  shield_pv=float(discount @ shield), fee_pv=float(discount @ fees),
                  adjusted_value=apv, equity=float(equity), implied_growth=implied,
                  largest_equity_call=float(max(0., -min(payouts[1:]))))
    return report, table
