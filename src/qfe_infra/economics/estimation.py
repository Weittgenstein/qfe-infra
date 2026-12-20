"""CE6. Deterministic Bayesian integration over persistence and log innovation scale."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr, ndtri

from .hank import hank_study
from .measurement import System, check_filter, rbc_systems
from .structural import require


@dataclass(frozen=True)
class Grid:
    max_rho: float
    min_sd: float
    max_sd: float
    prior_rho: float
    prior_sd: float
    rho_steps: int
    scale_steps: int = 128
    prior_rho_width: float = .15
    prior_log_sd_width: float = .5

    def __post_init__(self):
        require(0 < self.max_rho < 1 and 0 < self.min_sd < self.max_sd < np.inf
                and 0 <= self.prior_rho <= self.max_rho and self.min_sd <= self.prior_sd <= self.max_sd
                and min(self.prior_rho_width, self.prior_log_sd_width) > 0
                and all(type(n) is int and n >= 4 and n % 2 == 0 for n in (self.rho_steps, self.scale_steps)),
                "Invalid integration grid")

    @property
    def rhos(self):
        return np.linspace(0., self.max_rho, self.rho_steps+1)

    @property
    def sds(self):
        return np.geomspace(self.min_sd, self.max_sd, self.scale_steps+1)

    def log_prior(self, prior, stride):
        """Trapezoid weights in (rho, log sd), normalized separately on each mesh."""
        rho, sd = self.rhos[::stride], self.sds[::stride]
        require(prior in PRIORS and rho[-1] == self.max_rho and sd[-1] == self.max_sd,
                "Incompatible prior or grid")
        log_mass = np.zeros((len(rho), len(sd)))
        if prior == "regularized":
            log_mass -= .5*((rho[:, None]-self.prior_rho)/self.prior_rho_width)**2
            log_mass -= .5*(np.log(sd/self.prior_sd)/self.prior_log_sd_width)**2
        log_mass[[0, -1], :] -= np.log(2.)
        log_mass[:, [0, -1]] -= np.log(2.)
        return log_mass - logsumexp(log_mass)


PRIORS = ("flat", "regularized")
RBC = Grid(.96, .001, .06, .8, .006, 48)
HANK = Grid(.8, .00002, .0005, .4, .0001, 40)


@dataclass(frozen=True)
class Posterior:
    summary: dict
    mass: np.ndarray
    means: np.ndarray
    variances: np.ndarray

    def cdf(self, value):
        return float(np.sum(self.mass * ndtr((value-self.means)/np.sqrt(self.variances))))

    def quantile(self, probability):
        require(0 < probability < 1, "Invalid probability")
        bounds = self.means + ndtri(probability)*np.sqrt(self.variances)
        return brentq(lambda x: self.cdf(x)-probability, bounds.min()-1e-10, bounds.max()+1e-10)

    def gdp_forecast(self):
        """E[100*(exp(w/100)-1) | prefix], retaining both sources of uncertainty."""
        return float(100*np.sum(self.mass*np.expm1(self.means/100 + self.variances/20000)))


def _marginal(x, mass, name):
    mean = np.sum(mass*x)
    lower, upper = x[np.searchsorted(mass.cumsum(), [.05, .95])]
    return {name: mean, name+"_std": np.sqrt(np.sum(mass*(x-mean)**2)),
            name+"_p05": lower, name+"_p95": upper, name+"_edge_mass": mass[0]+mass[-1]}


def _posterior(grid, prior, likelihood, means, variances):
    log_joint = likelihood + grid.log_prior(prior, 1)
    evidence = logsumexp(log_joint)
    mass = np.exp(log_joint-evidence)
    require(abs(mass.sum()-1) < 1e-10, "Posterior normalization failed")
    rho, sd = grid.rhos, grid.sds
    i, j = np.unravel_index(np.argmax(likelihood), likelihood.shape)
    center = np.sum(means*mass)
    summary = dict(prior=prior, log_evidence=evidence, mle_rho=rho[i], mle_sd=sd[j],
                   max_log_likelihood=likelihood[i, j], effective_cells=1/np.sum(mass**2),
                   **_marginal(rho, mass.sum(axis=1), "rho"), **_marginal(sd, mass.sum(axis=0), "sd"),
                   predictive_mean=center,
                   predictive_std=np.sqrt(np.sum(mass*(variances+(means-center)**2))))
    coarse = likelihood[::2, ::2] + grid.log_prior(prior, 2)
    weights = np.exp(coarse-logsumexp(coarse))
    dr = abs(np.sum(weights*rho[::2, None])-summary["rho"])
    ds = abs(np.sum(weights*sd[::2])/summary["sd"]-1)
    summary.update(refinement_rho=dr, refinement_relative_sd=ds,
                   refinement_log_evidence=abs(logsumexp(coarse)-evidence))
    require(dr < .005 and ds < .015, "Posterior means require finer integration")
    return Posterior(summary, mass, means, variances)


def fit_prefixes(grid, systems, observations, stops):
    """At each prefix length n, score only y[:n] and predict y[n]. No estimated full-sample inputs."""
    stops = np.asarray(stops)
    require(stops.ndim == 1 and stops.size and stops.dtype.kind in "iu" and stops.min() >= 1
            and stops.max() <= len(observations) and np.all(stops[1:] > stops[:-1]),
            "Expected increasing prefix lengths")
    shape = (len(grid.rhos), len(grid.sds), len(stops))
    ll, means, variances = (np.empty(shape) for _ in range(3))
    for i, (rho, system) in enumerate(zip(grid.rhos, systems, strict=True)):
        require(system.rho == rho, "System and persistence grid mismatch")
        h = system.design
        for j, sd in enumerate(grid.sds):
            result = system.filter(observations[:stops[-1]], sd)
            ll[i, j] = np.cumsum(result.llf_obs)[stops-1]
            means[i, j] = system.drift + h @ result.predicted_state[:, stops]
            variances[i, j] = system.noise_sd**2 + np.einsum(
                "i,ijt,j->t", h, result.predicted_state_cov[:, :, stops], h)
    require(all(np.isfinite(x).all() for x in (ll, means, variances)) and variances.min() > 0,
            "Nonfinite likelihood or invalid prediction")
    for k in range(len(stops)):
        yield {name: _posterior(grid, name, ll[:, :, k], means[:, :, k], variances[:, :, k])
               for name in PRIORS}


def _hank_systems(jacobian):
    """A finite MA of news arrivals. A column alone would describe a one-period intervention."""
    n = len(jacobian)
    shift = np.eye(n, k=-1)
    systems, ratios = [], []
    for rho in HANK.rhos:
        impulse = jacobian @ (rho**np.arange(n))
        ratios.append(impulse[:-1] @ impulse[1:]/(impulse @ impulse))
        systems.append(System(shift, np.eye(n)[0], np.eye(n), 10000*impulse, 0., .1, rho))
    slope = np.min(np.diff(ratios)/np.diff(HANK.rhos))
    require(slope > 1e-4, "Unidentified HANK response")
    return systems, slope


def provenance():
    files = ("estimation.py", "dsge.py", "measurement.py")
    return dict(versions={k: version(k) for k in ("pandas", "statsmodels", "scipy")},
                sources={k: sha256(Path(__file__).with_name(k).read_bytes()).hexdigest() for k in files})


def recovery_study(**runtime):
    """Run the synthetic CE4 and CE5 recovery designs. Return summary and offline tables."""
    rbc, systems = rbc_systems(RBC.rhos, **runtime)
    hank, economies = hank_study(**runtime)
    cases = [("rbc", RBC, systems, rho, .006, seed) for rho, seed in
             ((.3, 606), (.6, 607), (.84, 608))]
    slopes = {}
    for economy in economies:
        name = "hank_" + str(economy["assets"])
        models, slopes[name] = _hank_systems(np.array(economy["jacobian"]["output"]))
        cases.append((name, HANK, models, .5, .0001, 609))
    start = perf_counter()
    fits, samples, diagnostics = [], [], []
    for name, grid, models, rho, sd, seed in cases:
        truth = models[np.flatnonzero(np.isclose(grid.rhos, rho)).item()]
        y = truth.simulate(320, sd, seed)
        case = dict(model=name, seed=seed, true_rho=rho, true_sd=sd)
        diagnostics.append(dict(**case, **check_filter(truth, y[:32], sd)))
        samples.extend(dict(**case, period=i, observed=v) for i, v in enumerate(y, 1))
        stops = [24, 320]
        for n, posteriors in zip(stops, fit_prefixes(grid, models, y, stops), strict=True):
            for fit in posteriors.values():
                stats = fit.summary
                dr, ds = abs(stats["rho"]-rho), abs(stats["sd"]/sd-1)
                if n == 320:
                    require(dr < .15 and ds < .20, "Synthetic recovery failed")
                fits.append(dict(**case, n=n, **stats, rho_abs_error=dr, sd_relative_error=ds))
    summary = dict(kind="synthetic", **provenance(), rbc=rbc, hank=hank, hank_min_moment_slopes=slopes,
                   grids=dict(rbc=asdict(RBC), hank=asdict(HANK)), priors=PRIORS,
                   observations=dict(rbc="annualized log percent", hank="log output in bp per model period"),
                   hank_measurement_sd=.1, python_study_seconds=perf_counter()-start)
    keys = ["model", "seed"]
    return summary, dict(observations=pd.DataFrame(samples).set_index(keys+["period"]),
                         recovery=pd.DataFrame(fits).set_index(keys+["n", "prior"]),
                         conditioning=pd.DataFrame(diagnostics).set_index(keys))
