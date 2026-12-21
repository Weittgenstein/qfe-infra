"""CE6. Linear structural responses and a one-sided Gaussian observation model."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular, toeplitz
from statsmodels.tsa.statespace.kalman_filter import KalmanFilter

from . import dsge
from .structural import array, benchmark, require


@dataclass(frozen=True)
class System:
    """One scalar innovation of unknown scale. Stationary covariance is for unit scale."""

    transition: np.ndarray
    selection: np.ndarray
    stationary: np.ndarray
    design: np.ndarray
    drift: float
    noise_sd: float
    rho: float

    def cross_covariances(self, n):
        """Cov(state[t], signal[t-j]) for j=0,...,n-1 excluding measurement noise."""
        cross = np.empty((n, len(self.design)))
        cross[0] = self.stationary @ self.design
        for j in range(1, n):
            cross[j] = self.transition @ cross[j-1]
        return cross

    def simulate(self, n, sd, seed):
        rng = np.random.default_rng(seed)
        x = sd * (np.linalg.cholesky(self.stationary) @ rng.normal(size=len(self.design)))
        observations = np.empty(n)
        for i in range(n):
            observations[i] = self.drift + self.design @ x + self.noise_sd*rng.normal()
            x = self.transition @ x + self.selection*sd*rng.normal()
        return observations

    def filter(self, observations, sd):
        """Return statsmodels' forward pass, including the prior for the next period."""
        y = np.asarray(observations)
        require(y.ndim == 1 and len(y) and y.dtype.kind in "fiu" and np.isfinite(y).all(),
                "Expected a complete numeric sequence")
        require(np.isfinite(sd) and sd > 0 and np.isfinite(self.noise_sd) and self.noise_sd > 0,
                "Expected positive standard deviations")
        d = len(self.design)
        kf = KalmanFilter(1, d, k_posdef=1, tolerance=0.)
        kf.bind(np.array(y, dtype=float, copy=True).reshape(1, -1))
        kf["transition"] = self.transition
        kf["selection"] = self.selection[:, None]
        kf["state_cov", 0, 0] = sd**2
        kf["design"] = self.design[None, :]
        kf["obs_intercept", 0] = self.drift
        kf["obs_cov", 0, 0] = self.noise_sd**2
        kf.initialize_known(np.zeros(d), self.stationary*sd**2)
        return kf.filter()


def check_filter(system, observations, sd):
    """Condition the joint normal directly on successive prefixes, without a Riccati recursion."""
    y = np.asarray(observations)
    result = system.filter(y, sd)
    n = len(y)
    cross = system.cross_covariances(n)*sd**2
    covariance = toeplitz(cross @ system.design) + np.eye(n)*system.noise_sd**2
    root = cholesky(covariance, lower=True)
    z = solve_triangular(root, y-system.drift, lower=True)
    variance = root.diagonal()**2
    ll = -.5*(np.log(2*np.pi*variance)+z**2)
    means, covs = [], []
    for t in range(1, n+1):
        load = solve_triangular(root[:t, :t], cross[:t][::-1], lower=True)
        means.append(load.T @ z[:t])
        covs.append(sd**2*system.stationary - load.T @ load)
    errors = dict(
        forecast=np.max(abs(result.forecasts[0] - (y-z*root.diagonal()))),
        variance=np.max(abs(result.forecasts_error_cov[0, 0] - variance)),
        state=np.max(abs(result.filtered_state.T - means)),
        covariance=np.max(abs(result.filtered_state_cov.transpose(2, 0, 1) - covs)),
        log_likelihood=abs(result.llf - ll.sum()),
        increments=np.max(abs(result.llf_obs - ll)))
    require(all(v < 1e-8 for v in errors.values()), "Gaussian conditioning mismatch")
    return errors


def _system(p, row):
    return System(array(row["transition"], (3, 3)), np.array([0., 1., 0.]),
                  array(row["stationary"], (3, 3)), array(row["design"], (3,)),
                  p["drift"], p["noise_sd"], row["rho"])


def _verify(p, result):
    policy_errors, covariance_errors, ratios = [], [], []
    for rho, row in zip(p["rhos"], result, strict=True):
        require(row["rho"] == rho and type(row["iterations"]) is int
                and 0 < row["iterations"] <= p["max_iter"] and 0 <= row["residual"] < p["tol"],
                "Unexpected persistence or policy failure")
        system = _system(p, row)
        F, P, b = system.transition, system.stationary, system.selection
        # CE4's independent stable-root solution pins down the first row of F.
        params = dict(dsge.calibration(), alpha=p["alpha"], beta=p["beta"], delta=p["delta"], rho_z=rho)
        k, output = dsge._linear(params, "rbc", rho**np.arange(3))[:, :2].T
        expected = [[k[2]/k[1]-rho, k[1], 0.], [0., rho, 0.], [p["alpha"], 1., 0.]]
        require(np.array_equal(system.design, [400*p["alpha"], 400., -400.])
                and abs(system.design @ F @ b - 400*(output[1]-output[0])) < 1e-8,
                "GDP growth measurement mismatch")
        policy_errors.append(float(np.max(abs(F-expected))))
        require(np.max(abs(np.linalg.eigvals(F))) < 1 and np.linalg.eigvalsh(P).min() > -1e-10,
                "Unstable state or indefinite covariance")
        covariance_errors.append(float(max(np.max(abs(P-P.T)), np.max(abs(P-F@P@F.T-np.outer(b,b))))))
        variance, lag = system.cross_covariances(2) @ system.design
        require(variance > 0, "No structural variation")
        ratios.append(lag/variance)
    require(max(policy_errors) < 1e-10 and max(covariance_errors) < 1e-10,
            "RBC policy or stationary covariance mismatch")
    # With the noise variance fixed, the ratio identifies persistence on this grid.
    slopes = np.diff(ratios)/np.diff(p["rhos"])
    require(np.all(slopes > 1e-4), "Unidentified persistence grid")
    return dict(policy_sup=max(policy_errors), lyapunov_sup=max(covariance_errors),
                min_moment_slope=slopes.min(), max_iterations=max(r["iterations"] for r in result))


def calibration(rhos):
    """CE4 parameters for the quarterly GDP measurement equation."""
    grid = np.asarray(rhos)
    require(grid.ndim == 1 and len(grid) >= 2 and grid.dtype.kind in "fiu"
            and np.all(np.diff(grid) > 0) and np.all((grid >= 0) & (grid < 1)),
            "Expected increasing stationary persistence grid")
    calibration = dsge.calibration()
    p = {k: calibration[k] for k in ("alpha", "beta", "delta")}
    p.update(rhos=grid.astype(float).tolist(), drift=2., noise_sd=.5, tol=1e-13, max_iter=1000)
    return p


UNITS = dict(time="quarter", state="log deviations", observation="annualized log percent",
             innovation="quarterly log TFP", covariance="unit innovation variance")


def rbc_systems(rhos, **runtime):
    """Compile the CE4 economy once for a sorted persistence grid, independent of data."""
    p = calibration(rhos)
    report, result = benchmark("measurement", UNITS, p, _verify, **runtime)
    return report, [_system(p, row) for row in result]
