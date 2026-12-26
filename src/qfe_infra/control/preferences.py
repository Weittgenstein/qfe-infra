"""Homogeneous preferences on positive consumption flows and terminal wealth."""
from dataclasses import dataclass
from math import exp, expm1, isclose

import numpy as np

from ..numeric import finite_array as _array, finite_real as _real


def positive(x, name):
    x = _real(x, name)
    if x <= 0:
        raise ValueError(f"Expected positive {name}")
    return x


@dataclass(frozen=True)
class Preferences:
    gamma: float
    rho: float
    bequest: float
    psi: float | None = None

    def __post_init__(self):
        for name in ("gamma", "rho", "bequest"):
            object.__setattr__(self, name, positive(getattr(self, name), name))
        if self.psi is not None:
            object.__setattr__(self, "psi", positive(self.psi, "psi"))
        if isclose(self.gamma, 1.) or isclose(self.elasticity, 1.):
            raise ValueError("Log utility and unit elasticity limits are unsupported")

    @property
    def elasticity(self):
        return 1 / self.gamma if self.psi is None else self.psi

    @property
    def p(self):
        return 1 - 1 / self.elasticity

    @property
    def q(self):
        return 1 - self.gamma

    def terminal(self, wealth: float) -> float:
        return (self.bequest * positive(wealth, "wealth")) ** self.q / self.q

    def step(self, consumption: float, dt: float, continuation, probabilities) -> float:
        """Aggregate a constant flow followed by a lottery over child values."""
        c = positive(consumption, "consumption")
        dt = positive(dt, "time step")
        v = _array(continuation, "continuation")
        prob = _array(probabilities, "probabilities")
        if (v.ndim != 1 or v.shape != prob.shape or (self.q * v <= 0).any()
                or (prob < 0).any() or abs(prob.sum() - 1) > 1e-12):
            raise ValueError("Invalid continuation lottery")
        discount = exp(-self.rho * dt)
        flow = -expm1(-self.rho * dt) / self.rho
        expected = float(prob @ v)
        if self.psi is None:
            return flow * c ** self.q / self.q + discount * expected
        total = flow * c ** self.p + discount * (self.q * expected) ** (self.p / self.q)
        return _real(total ** (self.q / self.p) / self.q, "utility")

    def aggregator(self, consumption, value):
        """Continuous-time flow f(c,V) and partial derivative f_V at fixed c."""
        c = _array(consumption, "consumption")
        v = _array(value, "value")
        if (c <= 0).any() or (self.q * v <= 0).any():
            raise ValueError("Invalid consumption or value")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if self.psi is None:
                return c ** self.q / self.q - self.rho * v, -self.rho
            z = c ** self.p * (self.q * v) ** (-self.p / self.q)
            scale = self.q / self.p
            return scale * v * (z - self.rho), (scale - 1) * z - scale * self.rho
