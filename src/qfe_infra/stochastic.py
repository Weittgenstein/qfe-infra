"""Shared diffusion tools. Time is in model years, prices in units of one currency."""

from dataclasses import dataclass
from math import exp, expm1, isfinite
from numbers import Real
from typing import Literal

import numpy as np


def _real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"Expected finite {name}")
    return float(value)


def _array(values, name):
    raw = np.asarray(values)
    if raw.dtype.kind not in "fiu" or not np.isfinite(raw).all():
        raise ValueError(f"Expected finite real {name}")
    return raw.astype(float, copy=False)


def _grid(times):
    grid = _array(times, "time grid")
    if grid.ndim != 1 or len(grid) < 2 or grid[0] != 0 or not np.all(np.diff(grid) > 0):
        raise ValueError("Expected increasing model years from zero")
    return grid


def _factor(correlation):
    corr = _array(correlation, "correlation")
    if (corr.ndim != 2 or not len(corr) or corr.shape[0] != corr.shape[1]
            or not np.allclose(corr, corr.T, rtol=0, atol=1e-13)
            or not np.allclose(corr.diagonal(), 1, rtol=0, atol=1e-13)
            or np.max(np.abs(corr)) > 1):
        raise ValueError("Expected a symmetric correlation matrix with unit diagonal")
    corr = (corr + corr.T) / 2
    try:
        return np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:
        # Permit perfectly correlated factors. Only clip eigenvalues at roundoff.
        values, vectors = np.linalg.eigh(corr)
        if values[0] < -32 * np.finfo(float).eps * len(corr):
            raise ValueError("Correlation must be positive semidefinite") from None
        return vectors * np.sqrt(np.maximum(values, 0))


def brownian_increments(times, *, paths: int, seed: int, correlation=((1.,),)) -> np.ndarray:
    """Return dW[path, interval, factor] with covariance dt * correlation per interval."""
    if type(paths) is not int or paths < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Expected positive integer paths and nonnegative integer seed")
    dt = np.diff(_grid(times))
    factor = _factor(correlation)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.standard_normal((paths, len(dt), len(factor)))
    if len(factor) > 1:
        draws = draws @ factor.T
    draws *= np.sqrt(dt)[None, :, None]
    return draws


@dataclass(frozen=True, kw_only=True)
class GBM:
    """dS/S = drift dt + volatility dW. Under Q the drift is the constant short rate."""

    spot: float
    volatility: float
    measure: Literal["P", "Q"]
    drift: float

    def __post_init__(self):
        for key in ("spot", "volatility", "drift"):
            object.__setattr__(self, key, _real(getattr(self, key), key))
        if self.spot <= 0 or self.volatility < 0 or self.measure not in ("P", "Q"):
            raise ValueError("Expected positive spot, nonnegative volatility and measure P or Q")

    @property
    def rate(self):
        if self.measure != "Q":
            raise ValueError("Pricing requires Q dynamics under the money-market numeraire")
        return self.drift

    @property
    def log_drift(self):
        return self.drift - 0.5 * self.volatility**2

    def moments(self, time):
        """Exact arithmetic level mean and variance at one horizon."""
        t = _real(time, "time")
        if t < 0:
            raise ValueError("Expected nonnegative model time")
        mean = self.spot * exp(self.drift * t)
        return mean, mean**2 * expm1(self.volatility**2 * t)

    def paths(self, times, increments):
        """Use one factor of dW[path, interval]. Return levels including the initial spot."""
        grid = _grid(times)
        dw = _array(increments, "Brownian increments")
        if dw.ndim != 2 or not len(dw) or dw.shape[1] != len(grid) - 1:
            raise ValueError("Expected one Brownian increment per path and interval")
        result = np.empty((len(dw), len(grid)))
        result[:, 0] = self.spot
        with np.errstate(over="raise", invalid="raise"):
            log_returns = self.log_drift * grid[1:] + self.volatility * dw.cumsum(axis=1)
            result[:, 1:] = self.spot * np.exp(log_returns)
        if not np.all(result > 0):
            raise FloatingPointError("GBM level underflow")
        return result


@dataclass(frozen=True)
class Generator1D:
    """Interior rows of a three-point diffusion generator, including boundary weights."""

    lower: np.ndarray
    diagonal: np.ndarray
    upper: np.ndarray

    def apply(self, values):
        """Evaluate Lf on the interior from all nodal values, including both boundaries."""
        f = _array(values, "nodal values")
        if f.shape != (len(self.diagonal) + 2,):
            raise ValueError("Expected one value per spatial node")
        return self.lower * (f[:-2] - f[1:-1]) + self.upper * (f[2:] - f[1:-1])


def diffusion_generator(nodes, *, drift, diffusion) -> Generator1D:
    """Center b f' + a² f''/2 on a nonuniform grid. Coefficients live at interior nodes."""
    x = _array(nodes, "spatial grid")
    if x.ndim != 1 or len(x) < 3 or not np.all(np.diff(x) > 0):
        raise ValueError("Expected at least three increasing spatial nodes")
    left, right = np.diff(x)[:-1], np.diff(x)[1:]
    b, a = (_array(v, name) for v, name in ((drift, "drift"), (diffusion, "diffusion")))
    if b.shape not in ((), left.shape) or a.shape not in ((), left.shape) or np.any(a < 0):
        raise ValueError("Expected scalar or interior coefficients and nonnegative diffusion")
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        lower = (a**2 - b * right) / (left * (left + right))
        upper = (a**2 + b * left) / (right * (left + right))
        diagonal = -lower - upper
    if (lower < 0).any() or (upper < 0).any():
        raise ValueError("Nonmonotone centered generator, refine the grid or use another stencil")
    for band in (lower, diagonal, upper):
        band.setflags(write=False)
    return Generator1D(lower, diagonal, upper)
