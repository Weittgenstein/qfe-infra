"""Static checks and strike holdout for a dated, dividend-free European chain."""
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from math import exp, isfinite, log, pi, sqrt
from typing import Literal

import numpy as np

from ..datasets.models import session_date
from ..numeric import finite_real as _real
from ..stochastic import GBM
from .curves import DiscountCurve, Quote, _visible
from .european import EuropeanOption, _cdf, black_scholes


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def greeks(model: GBM, option: EuropeanOption) -> Greeks:
    """Calendar theta per year, parallel rho and vega per unit, flat coefficients."""
    s, v, r, t = model.spot, model.volatility, model.rate, option.maturity
    if v == 0 or t == 0:
        raise ValueError("Greeks require positive volatility and time")
    sign = option.sign
    root = sqrt(t)
    pv = option.strike * exp(-r*t)
    d1 = (log(s/pv) + .5*v*v*t) / (v*root)
    density = exp(-.5*d1*d1) / sqrt(2*pi)
    cash = sign * pv * _cdf(sign*(d1-v*root))
    return Greeks(delta=sign*_cdf(sign*d1), gamma=density/(s*v*root),
                  vega=s*density*root, theta=-s*density*v/(2*root)-r*cash, rho=t*cash)


@dataclass(frozen=True, kw_only=True)
class OptionQuote(Quote):
    expiry: date
    strike: float
    kind: Literal["call", "put"]
    premium: float

    def __post_init__(self):
        super().__post_init__()
        if session_date(self.expiry) <= self.observed_at.date() or self.kind not in ("call", "put"):
            raise ValueError("Expected unexpired European call or put")
        for key in ("strike", "premium"):
            value = _real(getattr(self, key), key)
            if value <= 0:
                raise ValueError(f"Expected positive {key}")
            object.__setattr__(self, key, value)

    @property
    def key(self):
        return self.expiry, self.strike, self.kind


@dataclass(frozen=True)
class Repricing:
    quote: OptionQuote
    held_out: bool
    implied_vol: float
    fitted_vol: float
    price: float
    error: float
    sensitivities: Greeks


@dataclass(frozen=True)
class Calibration:
    curve: DiscountCurve
    spot: float
    rows: tuple[Repricing, ...]
    train_rmse: float
    holdout_rmse: float


def _check_chain(chain, spot, df, earlier):
    # Under deterministic rates, C/S is a call on discounted stock at K*D/S.
    # Include the exact (0, 1) endpoint in the spread tests.
    calls = {0.: 1.}
    for q in chain:
        k = q.strike*df/spot
        p = q.premium/spot
        lower, upper = (1-k, 1.) if q.kind == "call" else (k-1, k)
        if not max(lower, 0) < p < upper:
            raise ValueError(f"Outside strict price bounds at {q.key}")
        call = p if q.kind == "call" else p+1-k
        if k in calls and abs(calls[k]-call) > 1e-10:
            raise ValueError(f"Put-call parity violation at {q.key}")
        calls[k] = call
    x, y = np.array(list(calls.items())).T
    slopes = np.diff(y) / np.diff(x)
    if np.any(slopes >= 0) or np.any(slopes < -1-1e-10):
        raise ValueError(f"Vertical spread violation at {chain[0].expiry}")
    if np.any(np.diff(slopes) < -1e-10):
        raise ValueError(f"Butterfly violation at {chain[0].expiry}")
    for strikes, premiums in earlier:
        # Convexity bounds a later call above by its chord, or its last value to the right.
        if np.any(premiums > np.interp(strikes, x, y) + 1e-10):
            raise ValueError(f"Calendar violation at {chain[0].expiry}")
    earlier.append((x, y))


def calibrate_surface(curve: DiscountCurve, *, spot, quotes, held_out):
    """Fit one Black-Scholes volatility per expiry. Hold out both sides of each strike."""
    try:
        from scipy.optimize import brentq, least_squares
    except ImportError:
        raise RuntimeError('Install the pricing extra: pip install -e ".[pricing]"') from None
    spot = _real(spot, "spot")
    selected = _visible(quotes, curve.as_of, OptionQuote)
    reserved = frozenset((session_date(d), _real(k, "held-out strike")) for d, k in held_out)
    if spot <= 0 or not reserved or not reserved <= {q.key[:2] for q in selected}:
        raise ValueError("Expected positive spot and visible held-out strikes")
    rows, earlier = [], []
    variance = 0.
    for expiry, group in groupby(selected, key=lambda q: q.expiry):
        chain = tuple(group)
        t = curve.years(expiry)
        rate = curve.forward_rate(curve.dates[0], expiry)
        _check_chain(chain, spot, curve.discount(expiry), earlier)
        options = [(q, EuropeanOption(kind=q.kind, strike=q.strike, maturity=t)) for q in chain]
        train = [(q, opt) for q, opt in options if q.key[:2] not in reserved]
        if not train:
            raise ValueError(f"No training quotes at {expiry}")

        def model(vol):
            return GBM(spot=spot, volatility=vol, measure="Q", drift=rate)

        def errors(params):
            m = model(params[0])
            return [black_scholes(m, opt)-q.premium for q, opt in train]

        # Bracket in total standard deviation, independent of day count.
        upper = 16 / sqrt(t)
        def implied(q, opt):
            iv = brentq(lambda v: black_scholes(model(v), opt)-q.premium, 0., upper, xtol=1e-13)
            if iv <= 0 or abs(black_scholes(model(iv), opt)-q.premium) > 1e-9*spot:
                raise ValueError(f"Unresolved implied volatility at {q.key}")
            return iv

        implied_vols = {q.key: implied(q, opt) for q, opt in train}
        initial = float(np.median(list(implied_vols.values())))
        fit = least_squares(errors, x0=[initial], bounds=(0., upper),
                            ftol=1e-13, xtol=1e-13, gtol=1e-13)
        vol = float(fit.x[0])
        if not fit.success or not 0 < vol < upper or not isfinite(fit.cost):
            raise ValueError(f"Volatility fit failed at {expiry}")
        if vol*vol*t < variance - 1e-10:
            raise ValueError(f"Decreasing fitted total variance at {expiry}")
        variance = vol*vol*t
        m = model(vol)
        for q, opt in options:
            held = q.key[:2] in reserved
            iv = implied(q, opt) if held else implied_vols[q.key]
            price = black_scholes(m, opt)
            rows.append(Repricing(q, held, iv, vol, price, price-q.premium, greeks(m, opt)))

    def rmse(test):
        return float(np.sqrt(np.mean([r.error**2 for r in rows if r.held_out == test])))

    return Calibration(curve, spot, tuple(rows), rmse(False), rmse(True))
