"""A price-taking investor facing a correlated Ornstein-Uhlenbeck return predictor."""
from dataclasses import dataclass

import numpy as np

from ..numeric import finite_real as _real
from .market import Market
from .preferences import Preferences, positive


@dataclass(frozen=True)
class OpportunitySolution:
    states: np.ndarray
    remaining: np.ndarray
    log_equivalent: np.ndarray
    propensity: np.ndarray
    myopic: np.ndarray
    hedging: np.ndarray

    @property
    def weights(self):
        return self.myopic + self.hedging


def solve_opportunity(market: Market, preferences: Preferences, *, horizon, loading,
                      reversion, volatility, correlation, bound=4., nodes=161, steps=40):
    """Solve the homogeneous HJB by lines, with reflecting predictor boundaries.

    dx = -reversion*x dt + volatility dZ. The instantaneous Sharpe ratio
    equals its market value at zero plus loading*x. Time runs from maturity.
    """
    from scipy.integrate import solve_ivp
    from scipy.sparse import diags

    horizon, bound = positive(horizon, "horizon"), positive(bound, "state bound")
    eta, corr = _real(volatility, "state volatility"), _real(correlation, "correlation")
    kappa = positive(reversion, "mean reversion")
    if len(market.drift) != 1 or eta < 0 or abs(corr) > 1:
        raise ValueError("Expected a single asset, nonnegative volatility and valid correlation")
    if type(nodes) is not int or nodes < 5 or type(steps) is not int or steps < 1:
        raise ValueError("Invalid state or time grid")
    sigma = np.sqrt(market.covariance[0][0])
    x = np.linspace(-bound, bound, nodes)
    dx = x[1] - x[0]
    sharpe = (market.drift[0] - market.rate)/sigma + _real(loading, "loading")*x
    psi, gamma, q = preferences.elasticity, preferences.gamma, preferences.q
    if eta == 0 or kappa*bound*dx > eta**2:
        raise ValueError("Refine the predictor grid for a monotone OU generator")

    def slope(u):
        du = np.zeros_like(u)
        du[..., 1:-1] = (u[..., 2:] - u[..., :-2])/(2*dx)
        return du

    def rhs(tau, u):
        ux = slope(u)
        uxx = np.diff(np.pad(u, 1, mode="reflect"), n=2)/dx**2
        price = sharpe + q*corr*eta*ux
        flow = (np.exp((1-psi)*u) - psi*preferences.rho)/(psi-1)
        return (market.rate + flow + price**2/(2*gamma) - kappa*x*ux
                + .5*eta**2*(uxx + q*ux**2))

    times = np.linspace(0, horizon, steps+1)
    adjacency = diags([1., 1., 1.], [-1, 0, 1], shape=(nodes, nodes), format="csc")
    sol = solve_ivp(rhs, (0., horizon), np.full(nodes, np.log(preferences.bequest)),
                    method="BDF", t_eval=times, jac_sparsity=adjacency,
                    max_step=horizon/steps, rtol=1e-9, atol=1e-11)
    if not sol.success:
        raise ArithmeticError("Opportunity HJB failed to converge")
    u = sol.y.T
    m = np.exp((1-psi)*u)
    hedge = q*corr*eta*slope(u)/(gamma*sigma)
    if not np.isfinite(m).all() or (m <= 0).any() or not np.isfinite(hedge).all():
        raise ArithmeticError("Invalid opportunity policy")
    return OpportunitySolution(x, times, u, m, sharpe/(gamma*sigma), hedge)
