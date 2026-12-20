"""18A. Common valuation clocks, ACT/365F and explicitly matched payoffs."""
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid

from ..datasets.macro import vintage
from ..datasets.models import instant, session_date
from ..derivatives.curves import _visible
from ..derivatives.surface import OptionQuote, _check_chain
from ..econometrics import ols


@dataclass(frozen=True, kw_only=True)
class ListedOption(OptionQuote):
    symbol: str


@dataclass(frozen=True)
class VarianceForecast:
    symbol: str
    as_of: pd.Timestamp
    dates: tuple[date, ...]
    spot: float
    discounts: tuple[float, ...]
    physical: float
    physical_se: float
    risk_neutral: float

    @property
    def premium(self):
        return self.risk_neutral-self.physical


def _values(snapshot, series, days, unit):
    selected = [snapshot.get((series, day)) for day in days]
    if any(r is None or r.unit != unit or r.value is None or r.known.date() < r.period for r in selected):
        raise ValueError(f"Missing, early or incompatible {series} observation")
    return np.array([r.value for r in selected], dtype=float)


def _strip(curve, symbol, expiry, spot, quotes):
    if any(not isinstance(q, ListedOption) or q.symbol != symbol for q in quotes):
        raise ValueError("Option underlying mismatch")
    selected = _visible([q for q in quotes if q.expiry == expiry], curve.as_of, ListedOption)
    df = curve.discount(expiry)
    _check_chain(selected, spot, df, [])
    forward = spot/df
    strikes = np.unique([q.strike for q in selected])
    if np.sum(strikes < forward) < 2 or np.sum(strikes > forward) < 2:
        raise ValueError("Insufficient two-sided strike support")
    # Split the log payoff at a traded strike and retain the exact off-forward correction.
    anchor = strikes[strikes <= forward][-1]
    prices = {(q.strike, q.kind): q for q in selected}
    parts = []
    for kind, ks in (("put", strikes[strikes <= anchor]), ("call", strikes[strikes >= anchor])):
        if any((k, kind) not in prices for k in ks):
            raise ValueError("Incomplete option strip")
        premiums = np.array([prices[k, kind].premium for k in ks])
        parts.append(trapezoid(premiums/ks**2, ks)/df)
    ratio = forward/anchor
    value = 2*(sum(parts)+np.log(ratio)-(ratio-1))/curve.years(expiry)
    if not 0 < value < np.inf:
        raise ValueError("Invalid strip value")
    return value, selected


def _variation(x):
    # Log contract on each forward-normalized gross return.
    return 2*(np.expm1(x)-x)


def variance_premium(curve, *, symbol, calendar, spots, quotes):
    """Forecast on the declared fixing grid. Resample historical log returns by calendar-day gap."""
    days = tuple(session_date(d) for d in calendar)
    start = curve.as_of.date()
    if not symbol or days != tuple(sorted(set(days))) or start not in days or days[-1] <= start:
        raise ValueError("Invalid variance calendar")
    split = days.index(start)
    history, future = days[:split+1], days[split:]
    snapshot = vintage(spots, curve.as_of)
    levels = _values(snapshot, symbol, history, "USD")
    if levels.min() <= 0:
        raise ValueError("Nonpositive spot")
    discounts = tuple(curve.discount(d) for d in future)
    carry = -np.diff(np.log(discounts))
    gaps = np.diff([d.toordinal() for d in days])
    returns = np.diff(np.log(levels))
    expected, variance = 0., 0.
    for gap in np.unique(gaps[split:]):
        sample = returns[gaps[:split] == gap]
        if len(sample) < 2:
            raise ValueError("Insufficient matched gap history")
        # The same sample estimates every future interval with this gap.
        totals = _variation(sample[:, None]-carry[gaps[split:] == gap]).sum(axis=1)
        expected += totals.mean()
        variance += totals.var(ddof=1)/len(sample)
    t = curve.years(days[-1])
    q, selected = _strip(curve, symbol, days[-1], levels[-1], tuple(quotes))
    forecast = VarianceForecast(symbol, curve.as_of, future, levels[-1], discounts,
                                expected/t, np.sqrt(variance)/t, q)
    return forecast, selected


def realized_variance(forecast, spots, *, as_of):
    cutoff = instant(as_of)
    if cutoff.date() < forecast.dates[-1]:
        raise ValueError("Variance horizon has not matured")
    levels = _values(vintage(spots, cutoff), forecast.symbol, forecast.dates[1:], "USD")
    if levels.min() <= 0:
        raise ValueError("Nonpositive spot")
    x = np.diff(np.log(np.r_[forecast.spot, levels])+np.log(forecast.discounts))
    return _variation(x).sum()*365/(forecast.dates[-1]-forecast.dates[0]).days


def term_premium(curve, observations, *, history=60):
    """Gaussian short rates on equally spaced dated curve pillars. Survey anchors the next reset."""
    dates = curve.dates
    step = dates[1]-dates[0]
    if (len(dates) < 3 or type(history) is not int or history < 8
            or any(b-a != step for a, b in zip(dates, dates[1:]))):
        raise ValueError("Expected a regular term grid with history")
    observations = tuple(observations)
    # Lagged macro features are reconstructed at each reset, including the current one.
    records = []
    for j in range(history, -1, -1):
        stamp = curve.as_of-j*step
        day = stamp.date()
        snap = vintage(observations, stamp)
        row = dict(reset=stamp)
        for name, unit in (("short", "decimal annual cc"), ("activity", "index")):
            row[name] = _values(snap, name, [day], unit)[0]
            fact = snap[name, day]
            row.update({name+"_known": fact.known, name+"_revision": fact.revision,
                        name+"_source": fact.source})
        records.append(row)
    data = pd.DataFrame(records).set_index("reset")
    surprise = _values(snap, "survey_next", [dates[0]], "decimal annual cc")[0]
    survey = snap["survey_next", dates[0]]
    model = ols(data.short.shift(-1).iloc[:-1], data.iloc[:-1][["short", "activity"]])
    a, b, c = model.params
    if abs(b) >= 1:
        raise ValueError("Unstable physical short rate")
    dt, n = step.days/365, len(dates)-1
    forward = -np.diff(np.log(curve.factors))/dt
    if abs(data.short.iloc[-1]-forward[0]) > 1e-10:
        raise ValueError("First short reset and discount curve disagree")
    p = np.empty(n)
    p[0] = forward[0]
    adjustment = surprise-a-b*p[0]-c*data.activity.iloc[-1]
    for j in range(1, n):
        p[j] = a+b*p[j-1]+c*data.activity.iloc[-1]*.8**(j-1)+adjustment
    # Both measures share Gaussian shock exposures. Current reset is known.
    sd = np.sqrt(model.residuals @ model.residuals/model.df_resid)
    load = np.zeros((n, n))
    for j in range(1, n):
        load[j] = b*load[j-1]
        load[j, j] = sd
    total_var = ((dt*load.cumsum(axis=0))**2).sum(axis=1)
    years = dt*np.arange(1, n+1)
    q = forward+np.diff(np.r_[0., total_var])/(2*dt)
    fitted = np.exp(-dt*q.cumsum()+total_var/2)
    yields = -np.log(curve.factors[1:])/years
    convexity = total_var/(2*years)
    premia = yields-p.cumsum()*dt/years
    error = np.max(abs(fitted-curve.factors[1:]))
    if error > 1e-11 or not np.allclose(premia, (q-p).cumsum()*dt/years-convexity, atol=1e-12, rtol=0):
        raise ArithmeticError("Term decomposition failed")
    path = pd.DataFrame(dict(physical=p, risk_neutral=q, forward=forward, yield_cc=yields,
                             discount=curve.factors[1:], fitted=fitted, convexity=convexity,
                             mean_rate_sd=np.sqrt(total_var)/years, term_premium=premia),
                        index=pd.Index(dates[1:], name="interval_end"))
    return dict(coefficients=model.params.to_dict(), innovation_sd=sd, survey_next=surprise,
                survey_revision=survey.revision, survey_known=survey.known.isoformat(),
                survey_source=survey.source, intercept_adjustment=adjustment, max_error=error), path, data
