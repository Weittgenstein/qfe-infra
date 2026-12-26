"""Single-currency deterministic USD curves, ACT/365F, UTC valuation dates."""
from bisect import bisect_left
from dataclasses import dataclass, field
from datetime import date
from math import exp, fsum, isfinite, log

import pandas as pd

from ..datasets.models import instant, session_date
from ..numeric import finite_real as _real


@dataclass(frozen=True, kw_only=True)
class Quote:
    observed_at: pd.Timestamp
    published_at: pd.Timestamp
    available_at: pd.Timestamp
    revision: str

    def __post_init__(self):
        for key in ("observed_at", "published_at", "available_at"):
            object.__setattr__(self, key, instant(getattr(self, key)))
        if (self.observed_at > self.published_at or not isinstance(self.revision, str)
                or not self.revision.strip()):
            raise ValueError("Invalid quote chronology or revision")


def _visible(quotes, cutoff, kind):
    """Latest observed quote then latest published revision, only after both gates."""
    chosen, seen = {}, set()
    for q in quotes:
        if not isinstance(q, kind):
            raise ValueError("Unexpected quote type")
        if q.observed_at.date() != cutoff.date() or max(q.published_at, q.available_at) > cutoff:
            continue
        rank = q.observed_at, q.published_at
        key = q.key
        if (key, rank) in seen:
            raise ValueError(f"Ambiguous quote for {key}")
        seen.add((key, rank))
        if key not in chosen or rank > chosen[key][0]:
            chosen[key] = rank, q
    if not chosen:
        raise ValueError("No visible quotes on valuation date")
    return tuple(chosen[k][1] for k in sorted(chosen))


@dataclass(frozen=True, kw_only=True)
class ParRate(Quote):
    """Unit principal issued today, exact coupon dates, annual simple coupon."""
    payments: tuple[date, ...]
    rate: float

    def __post_init__(self):
        super().__post_init__()
        days = tuple(session_date(d) for d in self.payments)
        if not days or days[0] <= self.observed_at.date() or days != tuple(sorted(set(days))):
            raise ValueError("Expected increasing future payment dates")
        object.__setattr__(self, "payments", days)
        object.__setattr__(self, "rate", _real(self.rate, "coupon rate"))

    @property
    def key(self):
        return self.payments[-1]


def _years(a, b):
    return (b-a).days / 365


@dataclass(frozen=True, kw_only=True)
class DiscountCurve:
    as_of: pd.Timestamp
    quotes: tuple[ParRate, ...]
    dates: tuple[date, ...] = field(init=False)
    factors: tuple[float, ...] = field(init=False)

    def __post_init__(self):
        cutoff = instant(self.as_of)
        quotes = _visible(self.quotes, cutoff, ParRate)
        factors = {cutoff.date(): 1.0}
        for q in quotes:
            previous = cutoff.date()
            coupons = []
            for day in q.payments[:-1]:
                if day not in factors:
                    raise ValueError(f"Missing earlier pillar {day}")
                coupons.append(q.rate * _years(previous, day) * factors[day])
                previous = day
            redemption = 1 + q.rate * _years(previous, q.key)
            if redemption <= 0:
                raise ValueError("Nonpositive redemption")
            factor = (1 - fsum(coupons)) / redemption
            if not isfinite(factor) or factor <= 0:
                raise ValueError(f"Invalid discount factor at {q.key}")
            factors[q.key] = factor
        object.__setattr__(self, "as_of", cutoff)
        object.__setattr__(self, "quotes", quotes)
        object.__setattr__(self, "dates", tuple(factors))
        object.__setattr__(self, "factors", tuple(factors.values()))

    def years(self, maturity):
        if not self.dates[0] <= session_date(maturity) <= self.dates[-1]:
            raise ValueError("Outside discount curve")
        return _years(self.dates[0], maturity)

    def discount(self, maturity):
        self.years(maturity)
        i = bisect_left(self.dates, maturity)
        if self.dates[i] == maturity:
            return self.factors[i]
        a, b = self.dates[i-1:i+1]
        w = (maturity-a) / (b-a)
        return exp((1-w)*log(self.factors[i-1]) + w*log(self.factors[i]))

    def forward_rate(self, start, end):
        """Continuously compounded annualized rate between two dates."""
        if self.years(start) >= self.years(end):
            raise ValueError("Expected a positive forward interval")
        return (log(self.discount(start)) - log(self.discount(end))) / _years(start, end)


@dataclass(frozen=True)
class Forward:
    prepaid: float
    delivery_price: float
    discount: float

    def value(self, strike):
        return self.prepaid - self.discount * _real(strike, "delivery strike")


def forward(curve, *, spot, maturity, income=(), yield_rate=0., storage_rate=0.):
    """Long one unit. Explicit cash income or continuous proportional carry."""
    spot = _real(spot, "spot")
    t = curve.years(maturity)
    income = tuple(income)
    y = _real(yield_rate, "annual yield")
    u = _real(storage_rate, "annual storage rate")
    if t <= 0 or spot <= 0 or u < 0 or (income and (y or u)):
        raise ValueError("Invalid or mixed carry assumptions")
    flows = []
    for day, amount in income:
        if not 0 < curve.years(day) <= t or _real(amount, "income") < 0:
            raise ValueError("Invalid income date or amount")
        flows.append(curve.discount(day) * amount)
    prepaid = (spot - fsum(flows)) * exp((u-y)*t)
    df = curve.discount(maturity)
    if prepaid <= 0 or not isfinite(prepaid/df):
        raise ValueError("Invalid prepaid forward")
    return Forward(prepaid, prepaid/df, df)
