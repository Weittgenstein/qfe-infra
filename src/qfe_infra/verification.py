"""Numerical controls for small independent replications.

Keep the evidence unit, method and shared assumptions with each comparison.
No production estimator, pricer, simulator or optimizer is called here.
"""
from dataclasses import dataclass
from math import exp, log, pi, sqrt

import numpy as np
import pandas as pd

from .numeric import finite_array, finite_real


@dataclass(frozen=True)
class Comparison:
    """Absolute error at the worst coordinate of a same-unit comparison."""
    quantity: str
    unit: str
    method: str
    shared: str
    limitation: str
    tolerance: float
    count: int
    coordinate: tuple[int, ...]
    observed: float
    reference: float

    @property
    def error(self):
        return abs(self.observed - self.reference)

    def require(self):
        if not (np.isfinite(self.error) and self.error <= self.tolerance < np.inf):
            raise ArithmeticError(f"{self.quantity}{self.coordinate} differs by "
                                  f"{self.error} {self.unit}, tolerance {self.tolerance}")
        return self


def compare(quantity, observed, reference, *, unit, method, shared, limitation, tolerance):
    """Compare equal shapes. Match pandas labels exactly, without alignment or broadcasting."""
    if any(not isinstance(s, str) or not s.strip() for s in (quantity, unit, method, shared, limitation)):
        raise ValueError("Document the quantity, unit, reference, shared work and limit")
    tol = finite_real(tolerance, "absolute tolerance")
    for x, y in ((observed, reference), (reference, observed)):
        if isinstance(x, (pd.Series, pd.DataFrame)):
            if (type(x) is not type(y) or not x.index.is_unique or not x.index.equals(y.index)
                    or (x.ndim == 2 and (not x.columns.is_unique or not x.columns.equals(y.columns)))):
                raise ValueError("Quantity labels differ or repeat")
        raw = np.asarray(x)
        if raw.dtype.kind in "iu" and (raw.max(initial=0) > 2**53 or raw.min(initial=0) < -(2**53)):
            raise ValueError("Use an exact integer audit beyond the binary64 integer range")
    a, b = finite_array(observed, "observations"), finite_array(reference, "reference")
    if not a.size or a.shape != b.shape or tol < 0:
        raise ValueError("Expected identical nonempty shapes and nonnegative tolerance")
    with np.errstate(over="raise"):
        index = tuple(map(int, np.unravel_index(abs(a-b).argmax(), a.shape)))
    return Comparison(quantity, unit, method, shared, limitation, tol, a.size, index,
                      float(a[index]), float(b[index]))


def check_ewma(returns, fit, *, as_of, decay, steps, tolerance=1e-14):
    """Check the entire pre-session variance path and subsequent forecasts by convolution."""
    decay = finite_real(decay, "decay")
    if (not 0 < decay < 1 or type(steps) is not int or steps < 1
            or not isinstance(returns, pd.Series) or not returns.index.is_unique
            or not returns.index.is_monotonic_increasing or as_of not in returns.index):
        raise ValueError("Expected an ordered time series, observed cutoff and valid EWMA settings")
    position = returns.index.get_loc(as_of)
    if not isinstance(position, (int, np.integer)):
        raise ValueError("Require a single observed cutoff")
    sample = returns.iloc[:position+1]
    if (len(sample) < 2 or fit.cutoff != sample.index[-1] or fit.parameters != {"decay": decay}
            or not sample.index.equals(fit.conditional_variance.index)
            or not np.isnan(fit.conditional_variance.iloc[0])):
        raise ValueError("EWMA cutoff, parameters, initialization or labels differ")
    # First squared return carries the entire initial weight. Every later
    # observation enters with weight (1-decay), geometrically discounted.
    r2 = finite_array(sample, "returns")**2
    r2[1:] *= 1-decay
    updated = np.convolve(r2, decay**np.arange(len(r2)))[:len(r2)]
    history = pd.Series(updated[:-1], index=sample.index[1:])
    future = pd.Series(updated[-1], index=pd.RangeIndex(1, steps+1))
    evidence = dict(method="Explicit geometric weights", tolerance=tolerance,
                    shared="Decimal return prefix and squared first observation",
                    limitation="Zero mean, fixed decay. No forecast accuracy test")
    return (
        compare("Conditional variance", fit.conditional_variance.iloc[1:], history,
                unit="decimal return squared per session", **evidence),
        compare("Forecast variance", fit.forecasts, future,
                unit="decimal return squared per session", **evidence),
        compare("Integrated variance", fit.integrated_variance, steps*updated[-1],
                unit="decimal return squared over horizon", **evidence),
    )


def iv_two_way_reference(y, x, z, clusters):
    """2SLS with a debiased two-way cluster sandwich, using two QR factorizations.

    Supply full design matrices. Include the constant, controls and any
    fixed effects in both X and Z. No weights or absorbed degrees of freedom.
    """
    if (not isinstance(y, pd.Series) or not y.index.is_unique
            or y.index.to_frame(index=False).isna().any().any()
            or any(not isinstance(m, pd.DataFrame) or not m.index.equals(y.index)
                   or not m.columns.is_unique for m in (x, z, clusters))
            or clusters.shape[1] != 2 or clusters.isna().any().any()):
        raise ValueError("Supply aligned named designs and two complete clustering dimensions")
    design, instruments = finite_array(x, "X"), finite_array(z, "Z")
    outcome = finite_array(y, "outcomes")
    n, k = design.shape
    if (not 0 < k <= instruments.shape[1] < n
            or np.linalg.matrix_rank(instruments) != instruments.shape[1]):
        raise ValueError("Require full-rank instruments and residual degrees of freedom")
    basis, _ = np.linalg.qr(instruments)
    projected = basis @ (basis.T @ design)
    cutoff = np.finfo(float).eps * max(n, k) * np.linalg.norm(design, ord=2)
    if np.linalg.matrix_rank(projected, tol=cutoff) != k:
        raise ValueError("Projected design lacks rank")
    q, r = np.linalg.qr(projected)
    beta = np.linalg.solve(r, q.T @ outcome)
    # Fitted instruments determine the influence weights. Structural errors
    # use actual regressors, including the endogenous variables.
    influence = np.linalg.solve(r, q.T).T * (outcome - design @ beta)[:, None]

    def variance(keys):
        groups = {}
        for key, row in zip(keys, influence, strict=True):
            if key not in groups:
                groups[key] = np.zeros(k)
            groups[key] += row
        count = len(groups)
        if count < 2:
            raise ValueError("Need at least two clusters in each dimension")
        totals = np.stack(list(groups.values()))
        correction = (n-1)/(n-k) * count/(count-1)
        return correction * (totals.T @ totals)

    first, second = clusters.iloc[:, 0], clusters.iloc[:, 1]
    covariance = variance(first) + variance(second) - variance(zip(first, second))
    if not np.isfinite(covariance).all() or not np.isfinite(beta).all():
        raise ArithmeticError("Unrepresentable two-stage estimate or covariance")
    return pd.Series(beta, index=x.columns), pd.DataFrame(covariance, index=x.columns, columns=x.columns)


def european_reference(*, kind, spot, strike, maturity, rate, volatility, dividend=0.):
    """Integrate discounted payoffs and normal density derivatives under Q.

    The dividend yield and interest rate are continuously compounded.
    Derivatives are with respect to raw spot, volatility and rate. Calendar
    theta is per year. The numerical control is for moderate moneyness.
    """
    from scipy.integrate import quad_vec

    s, k, t, r, v, d = (finite_real(x, "option input") for x in
                         (spot, strike, maturity, rate, volatility, dividend))
    if kind not in ("call", "put") or min(s, k, t, v) <= 0:
        raise ValueError("Expected a call or put with strictly positive spot, strike, time and volatility")
    drift = r-d-v*v/2
    width = v*sqrt(t)
    boundary = (log(k/s)-drift*t)/width
    if not 1e-4 < width < 3 or abs(boundary) > 8:
        raise ValueError("Outside the quadrature control's width or moneyness range")

    def integrand(z):
        # The spot leg tilts a standard normal by one log-price standard
        # deviation. Separating the legs avoids exponentiating a far tail.
        spot_leg = s*exp(-d*t - .5*(z-width)**2)
        cash_leg = k*exp(-r*t - .5*z*z)
        weighted = abs(spot_leg-cash_leg) / sqrt(2*pi)
        mean_score = z/width
        scale_score = (z*z-1)/width
        delta = mean_score/s
        gamma = (scale_score/width - mean_score)/s**2
        vega = sqrt(t)*scale_score - v*t*mean_score
        theta = r - drift*mean_score - width*scale_score/(2*t)
        rho = t*(mean_score-1)
        return weighted*np.array([1., delta, gamma, vega, theta, rho])

    limits = (boundary, np.inf) if kind == "call" else (-np.inf, boundary)
    result, error, info = quad_vec(integrand, *limits, points=(0., width),
                                   epsabs=1e-10, epsrel=1e-12, full_output=True)
    if not info.success or not np.isfinite(result).all() or not error <= 1e-8:
        raise ArithmeticError("Density quadrature did not meet its absolute error budget")
    return dict(zip(("price", "delta", "gamma", "vega", "theta", "rho"), map(float, result), strict=True))


def minimum_variance_gap(covariance, weights, *, budget, cap, tolerance=1e-9):
    """Largest improving pairwise slope for a feasible box-and-budget portfolio.

    For objective w'Σw/2, transferring weight from i to j changes cost at
    rate (Σw)[j] - (Σw)[i]. An optimum admits no improving transfer.
    """
    b, u, tol = (finite_real(x, "portfolio input") for x in (budget, cap, tolerance))
    if (not isinstance(weights, pd.Series) or not isinstance(covariance, pd.DataFrame)
            or not len(weights) or not weights.index.is_unique or not weights.index.equals(covariance.index)
            or not weights.index.equals(covariance.columns) or not 0 < b <= 1 or not 0 < u <= 1
            or b > len(weights)*u + 1e-12 or not 0 <= tol < min(b/len(weights), u/2)):
        raise ValueError("Expected aligned assets and feasible portfolio settings")
    w = finite_array(weights, "weights")
    matrix = finite_array(covariance, "annual covariance")
    if (not np.allclose(matrix, matrix.T, rtol=0, atol=1e-12)
            or np.linalg.eigvalsh(matrix).min() < -1e-12):
        raise ValueError("Expected symmetric positive semidefinite covariance")
    if abs(w.sum()-b) > tol or w.min() < -tol or w.max() > u+tol:
        raise ValueError("Infeasible weights")
    gradient = matrix @ w
    sell, buy = gradient[w > tol], gradient[w < u-tol]
    if not sell.size or not np.isfinite(gradient).all():
        raise ArithmeticError("Unresolved active set or gradient")
    return max(0., float(sell.max()-buy.min())) if buy.size else 0.
