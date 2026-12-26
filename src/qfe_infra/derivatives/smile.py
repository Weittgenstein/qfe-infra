"""A dated lognormal mixture with a common forward and nonnegative regime weights."""
from dataclasses import dataclass
from itertools import groupby
from math import fsum, log, sqrt

import numpy as np

from ..numeric import finite_array as _array, finite_real as _real
from ..stochastic import GBM
from .curves import DiscountCurve, _visible
from .european import EuropeanOption, black_scholes
from .surface import OptionQuote, _check_chain


def _components(curve, spot, vols, expiry, kind, strike):
    option = EuropeanOption(kind=kind, strike=strike, maturity=curve.years(expiry))
    r = curve.forward_rate(curve.dates[0], expiry)
    return [black_scholes(GBM(spot=spot, volatility=v, drift=r, measure="Q"), option)
            for v in vols]


@dataclass(frozen=True, kw_only=True)
class Mixture:
    """Sample a constant volatility once at inception under Q. No dividends."""
    curve: DiscountCurve
    spot: float
    vols: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        s = _real(self.spot, "spot")
        v, p = _array(self.vols, "volatilities"), _array(self.weights, "weights")
        if (s <= 0 or v.ndim != 1 or not len(v) or (v <= 0).any() or (np.diff(v) <= 0).any()
                or p.shape != v.shape or (p < 0).any() or abs(fsum(p) - 1.) > 1e-12):
            raise ValueError("Expected positive spot, increasing volatilities and probabilities")
        object.__setattr__(self, "spot", s)
        object.__setattr__(self, "vols", tuple(map(float, v)))
        object.__setattr__(self, "weights", tuple(map(float, p)))

    def price(self, *, expiry, kind, strike):
        prices = _components(self.curve, self.spot, self.vols, expiry, kind, strike)
        return float(np.dot(self.weights, prices))

    def local_volatility(self, *, day, level):
        """Conditional RMS volatility given the stock level at a positive horizon."""
        t = self.curve.years(day)
        x = _real(level, "stock level")
        if t <= 0 or x <= 0:
            raise ValueError("Expected positive time and stock level")
        log_moneyness = log(x) + log(self.curve.discount(day)) - log(self.spot)
        v, p = np.array(self.vols), np.array(self.weights)
        z = (log_moneyness + .5 * v**2 * t) / (v * sqrt(t))
        with np.errstate(divide="ignore"):
            scores = np.log(p) - np.log(v) - .5 * z**2
        likelihood = np.exp(scores - scores.max())
        return sqrt(np.average(v**2, weights=likelihood))


@dataclass(frozen=True)
class SmileFit:
    model: Mixture
    training: tuple[OptionQuote, ...]
    price_rmse: float
    condition_number: float
    gradient_gap: float


def fit_smile(curve: DiscountCurve, *, spot, quotes, vols):
    """Fit only supplied training strikes. Retain both sides of test strikes outside the call."""
    from scipy.optimize import minimize

    vols = tuple(vols)
    if len(vols) < 2:
        raise ValueError("Need at least two volatility regimes")
    initial = np.full(len(vols), 1/len(vols))
    prior = Mixture(curve=curve, spot=spot, vols=vols, weights=initial)
    sample = _visible(quotes, curve.as_of, OptionQuote)
    earlier = []
    for day, group in groupby(sample, key=lambda q: q.expiry):
        _check_chain(tuple(group), prior.spot, curve.discount(day), earlier)
    matrix = np.array([_components(curve, prior.spot, vols, q.expiry, q.kind, q.strike)
                       for q in sample])
    # Eliminate the common level before fitting. A call and put at the same
    # strike have identical volatility exposures under parity.
    design = (matrix - matrix[:, -1:]) / prior.spot
    target = (np.array([q.premium for q in sample]) - matrix[:, -1]) / prior.spot
    contrasts = design[:, :-1]
    if np.linalg.matrix_rank(contrasts, tol=1e-12) < len(vols)-1:
        raise ValueError("Training strikes cannot identify the mixture weights")
    scale = np.linalg.norm(contrasts, ord=2)**2

    def objective(p):
        err = design @ p - target
        return .5 * err @ err / scale, design.T @ err / scale

    result = minimize(objective, initial, method="SLSQP", jac=True, bounds=[(0., 1.)]*len(vols),
                      constraints=dict(type="eq", fun=lambda p: p.sum()-1,
                                       jac=lambda p: np.ones_like(p)),
                      options={"ftol": 1e-15, "maxiter": 1000})
    p = result.x
    gradient = objective(p)[1]
    gap = float(gradient @ p - gradient.min())
    if not result.success or not np.isfinite(gap) or gap > 1e-7:
        raise ArithmeticError("Smile fit failed the simplex optimality check")
    model = Mixture(curve=curve, spot=prior.spot, vols=vols, weights=p)
    rmse = prior.spot * np.sqrt(np.mean((design @ p - target)**2))
    return SmileFit(model, sample, float(rmse), float(np.linalg.cond(contrasts)), gap)
