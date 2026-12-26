"""Dated cash flows and optional QuantLib comparisons on an ACT/365F clock."""
from contextlib import contextmanager
from dataclasses import dataclass
from math import exp, fsum
from threading import RLock

from ..numeric import finite_real as _real
from .curves import DiscountCurve
from .european import EuropeanOption


def present_value(curve: DiscountCurve, flows, *, spread=0.):
    """PV for future signed USD amounts with a continuous parallel zero spread."""
    z = _real(spread, "spread")
    amounts = [_real(amount, "cash flow") * curve.discount(day) * exp(-z * curve.years(day))
               for day, amount in flows]
    if not amounts:
        raise ValueError("Expected nonempty dated flows")
    return fsum(amounts)


# QuantLib evaluationDate is process-global in common builds. Serialize this
# adapter and restore caller settings even when construction or pricing fails.
_LOCK = RLock()


@contextmanager
def _library(curve):
    try:
        import QuantLib as ql
    except ImportError:
        raise RuntimeError("Install QuantLib for the optional pricing backend") from None
    with _LOCK, ql.SavedSettings():
        day = ql.Date.from_date
        start = day(curve.dates[0])
        ql.Settings.instance().evaluationDate = start
        yield ql, day, start, ql.Actual365Fixed()


def quantlib_check(curve: DiscountCurve, flows):
    """Bootstrap dated par bonds again and compare discounts, forwards and signed PV."""
    flows = tuple(flows)
    pv = present_value(curve, flows)
    with _library(curve) as (ql, day, start, dc):
        helpers = []
        for q in curve.quotes:
            schedule = ql.Schedule([start, *map(day, q.payments)])
            helpers.append(ql.FixedRateBondHelper(
                ql.QuoteHandle(ql.SimpleQuote(100.)), 0, 100., schedule, [q.rate],
                dc, ql.Unadjusted, 100., start))
        ref = ql.PiecewiseLogLinearDiscount(start, helpers, dc)
        dates = sorted(set(curve.dates).union(d for d, _ in flows))
        discount = max(abs(curve.discount(d) - ref.discount(day(d))) for d in dates)
        forward = max(abs(curve.forward_rate(a, b) -
                          ref.forwardRate(day(a), day(b), dc, ql.Continuous).rate())
                      for a, b in zip(dates, dates[1:]))
        value = fsum(ql.SimpleCashFlow(v, day(d)).amount() * ref.discount(day(d))
                     for d, v in flows)
        return dict(version=ql.__version__, discount_error=discount, forward_error=forward,
                    pv=pv, quantlib_pv=value, pv_error=abs(pv - value))


@dataclass(frozen=True, kw_only=True)
class Heston:
    """Annual risk-neutral variance parameters with instantaneous spot correlation."""
    initial: float
    mean: float
    reversion: float
    vol_of_variance: float
    correlation: float

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = _real(getattr(self, name), name)
            if not (-1 < value < 1 if name == "correlation" else value > 0):
                raise ValueError(f"Invalid Heston {name}")
            object.__setattr__(self, name, value)

    def price(self, curve: DiscountCurve, *, spot, expiry, kind, strike):
        """European value with no dividends under a deterministic discount curve."""
        spot = _real(spot, "spot")
        option = EuropeanOption(kind=kind, strike=strike, maturity=curve.years(expiry))
        if spot <= 0 or option.maturity == 0:
            raise ValueError("Expected positive spot and time")
        with _library(curve) as (ql, day, start, dc):
            discount = ql.DiscountCurve(list(map(day, curve.dates)), curve.factors, dc)
            process = ql.HestonProcess(ql.YieldTermStructureHandle(discount),
                ql.YieldTermStructureHandle(ql.FlatForward(start, 0., dc)),
                ql.QuoteHandle(ql.SimpleQuote(spot)), self.initial, self.reversion, self.mean,
                self.vol_of_variance, self.correlation)
            payoff = ql.PlainVanillaPayoff(ql.Option.Call if kind == "call" else ql.Option.Put,
                                          option.strike)
            claim = ql.VanillaOption(payoff, ql.EuropeanExercise(day(expiry)))
            claim.setPricingEngine(ql.AnalyticHestonEngine(ql.HestonModel(process)))
            value = claim.NPV()
        pv = curve.discount(expiry) * option.strike
        if not max(0., option.sign * (spot - pv)) - 1e-10 <= value <= (
                spot if option.sign > 0 else pv) + 1e-10:
            raise ArithmeticError("Heston price violates static bounds")
        return value
