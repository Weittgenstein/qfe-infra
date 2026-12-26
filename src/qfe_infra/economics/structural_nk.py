"""CE23. Three-shock quarterly New Keynesian model and dated US reference exercise."""
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr
from statsmodels.tsa.statespace.kalman_smoother import KalmanSmoother

from ..datasets.macro import fred, vintage
from ..datasets.models import instant
from ..numeric import finite_array as _array, finite_real as _real


SHOCKS = ("natural_rate", "cost_push", "policy")
OBSERVABLES = ("consumption_growth", "inflation", "funds_rate")


def _triple(value, name):
    v = _array(value, name)
    if v.shape != (3,):
        raise ValueError(f"Expected three entries for {name}")
    return tuple(map(float, v))


def _sample(observations):
    y = _array(observations, "quarterly sample")
    if y.ndim != 2 or y.shape[1] != 3 or not len(y):
        raise ValueError("Expected quarterly rows with three observables")
    return y


@dataclass(frozen=True, kw_only=True)
class NK:
    """Shock units are quarterly percentage points. Measurements are annualized."""
    beta: float = .995
    sigma: float = 1.
    kappa: float = .1
    inflation_response: float = 1.5
    gap_response: float = .125
    persistence: tuple = (.75, .5, .8)
    scale: tuple = (.15, .1, .1)
    intercept: tuple = (2., 2., 4.)
    noise: tuple = (1., .25, .1)

    def __post_init__(self):
        for name in ("beta", "sigma", "kappa", "inflation_response", "gap_response"):
            object.__setattr__(self, name, _real(getattr(self, name), name))
        for name in ("persistence", "scale", "intercept", "noise"):
            object.__setattr__(self, name, _triple(getattr(self, name), name))
        if (not 0 < self.beta < 1 or self.sigma <= 0 or self.kappa <= 0
                or max(map(abs, self.persistence)) >= 1 or min(self.scale+self.noise) <= 0):
            raise ValueError("Expected stationary shocks and positive structural scales")

    def equations(self):
        lhs = np.array([[self.sigma+self.gap_response, self.inflation_response],
                        [-self.kappa, 1.]])
        rhs = np.array([[self.sigma, 1.], [0., self.beta]])
        return lhs, rhs

    def roots(self):
        lhs, rhs = self.equations()
        return np.sort(np.abs(np.linalg.eigvals(np.linalg.solve(rhs, lhs))))

    def solve(self):
        """Unique stationary solution conditional on three independent AR(1) shocks."""
        if self.roots()[0] <= 1+1e-8:
            raise ValueError("Expected two unstable jump roots away from the unit circle")
        a, b = self.equations()
        drivers = np.array([[1., 0., -1.], [0., 1., 0.]])
        response = np.column_stack([np.linalg.solve(a-r*b, drivers[:, j])
                                    for j, r in enumerate(self.persistence)])
        rule = np.array([self.gap_response, self.inflation_response]) @ response
        rule[2] += 1.
        structural = np.vstack([response, rule])
        # Keep the lag for the growth observation. In levels the output gap
        # and detrended log consumption coincide in this closed economy.
        lag = np.zeros((3, 3))
        lag[0] = -response[0]
        h = 4*np.hstack([structural, lag])
        rho, zero = np.diag(self.persistence), np.zeros((3, 3))
        transition = np.block([[rho, zero], [np.eye(3), zero]])
        variance = np.diag(np.square(self.scale)/(1-np.square(self.persistence)))
        stationary = np.block([[variance, rho@variance], [rho@variance, variance]])
        return Solution(self, structural, transition, h, stationary)


@dataclass(frozen=True)
class Solution:
    model: NK
    response: np.ndarray
    transition: np.ndarray
    design: np.ndarray
    stationary: np.ndarray

    def kalman(self, observations, *, smooth=False):
        """Stationary initial law. Smoothing uses later observations and is retrospective."""
        y = _sample(observations)
        k = KalmanSmoother(3, 6, k_posdef=3, tolerance=0.)
        k.bind(np.array(y.T, dtype=float, order="F", copy=True))
        k["transition"] = self.transition
        k["selection"] = np.eye(6, 3)
        k["state_cov"] = np.diag(np.square(self.model.scale))
        k["design"] = self.design
        k["obs_intercept"] = np.asarray(self.model.intercept)
        k["obs_cov"] = np.diag(np.square(self.model.noise))
        k.initialize_known(np.zeros(6), self.stationary)
        return k.smooth() if smooth else k.filter()

    def scenario(self, observations, *, periods, innovation=(0., 0., 0.)):
        """Conditional means with a surprise in the next quarter and no further surprises."""
        if type(periods) is not int or periods < 1:
            raise ValueError("Expected positive integer horizon")
        state = self.kalman(observations).predicted_state[:, -1].copy()
        state[:3] += _triple(innovation, "innovation")
        result = []
        for _ in range(periods):
            result.append(self.design @ state + self.model.intercept)
            state = self.transition @ state
        return np.array(result)

    def historical(self, observations):
        """Smoothed signal by persistent driver, including inherited initial conditions."""
        y = _sample(observations)
        smoothed = self.kalman(y, smooth=True).smoothed_state.T
        pieces = (smoothed[:, None, :3]*self.design[:, :3]
                  + smoothed[:, None, 3:]*self.design[:, 3:])
        residual = y - self.model.intercept - pieces.sum(axis=2)
        innovations = smoothed[:, :3] - smoothed[:, 3:]*self.model.persistence
        return pieces, residual, innovations

    def simulate(self, *, periods, seed):
        if type(periods) is not int or periods < 1 or type(seed) is not int or seed < 0:
            raise ValueError("Expected positive periods and nonnegative integer seed")
        rng = np.random.default_rng(seed)
        state = np.linalg.cholesky(self.stationary) @ rng.normal(size=6)
        rows = []
        for _ in range(periods):
            noise = rng.normal(size=3)*self.model.noise
            rows.append(self.design @ state + self.model.intercept + noise)
            state = self.transition @ state
            state[:3] += rng.normal(size=3)*self.model.scale
        return np.array(rows)


def impulse_error(solution, *, horizon=12, tail=400):
    """Backward induction on the uneliminated three-equation system with a zero terminal state."""
    if any(type(v) is not int or v < 1 for v in (horizon, tail)):
        raise ValueError("Invalid horizon")
    p = solution.model
    lhs = np.array([[p.sigma, 0., 1.], [-p.kappa, 1., 0.],
                    [-p.gap_response, -p.inflation_response, 1.]])
    expect = np.array([[p.sigma, 1., 0.], [0., p.beta, 0.], [0., 0., 0.]])
    value = np.zeros((3, 3))
    error = 0.
    for t in reversed(range(horizon+tail)):
        drivers = np.diag(np.power(p.persistence, t))
        value = np.linalg.solve(lhs, expect@value + drivers)
        if t < horizon:
            error = max(error, np.max(abs(solution.response@drivers - value)))
    return float(error)


def conditioning_error(solution, observations):
    """Independent dense Gaussian projection for short complete panels."""
    y = _sample(observations)
    n = len(y)
    if n > 64:
        raise ValueError("Use a short prefix for the dense check")
    z = np.kron(np.eye(n), solution.design)
    blocks = [np.linalg.matrix_power(solution.transition, lag)@solution.stationary for lag in range(n)]
    full = np.block([[blocks[i-j] if i >= j else blocks[j-i].T for j in range(n)] for i in range(n)])
    cross = full @ z.T
    covariance = z @ cross + np.diag(np.tile(np.square(solution.model.noise), n))
    root = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(root, (y - solution.model.intercept).ravel())
    smoother = cross @ np.linalg.solve(root.T, whitened)
    ll = -.5*(whitened@whitened + 3*n*np.log(2*np.pi)) - np.log(root.diagonal()).sum()
    result = solution.kalman(y, smooth=True)
    return dict(likelihood=float(abs(result.llf-ll)),
                smoother=float(np.max(abs(result.smoothed_state.T.ravel()-smoother))))


def identification(model: NK):
    """Local sensitivity of lag 0–2 covariances to transformed AR and scale parameters."""
    def moments(theta):
        p = replace(model, persistence=np.tanh(theta[:3]), scale=np.exp(theta[3:]))
        system = p.solve()
        cross = system.stationary @ system.design.T
        terms = []
        for _ in range(3):
            terms.extend((system.design @ cross).ravel())
            cross = system.transition @ cross
        return np.array(terms)

    x = np.r_[np.arctanh(model.persistence), np.log(model.scale)]
    def jac(step):
        return np.array([(moments(x+h)-moments(x-h))/(2*step) for h in step*np.eye(6)]).T

    a, b = jac(1e-5), jac(2e-5)
    values = np.linalg.svd(a, compute_uv=False)
    return dict(singular_values=values.tolist(), rank=int((values > values[0]*1e-8).sum()),
                step_error=float(np.max(abs(a-b))))


@dataclass(frozen=True)
class Posterior:
    models: tuple[NK, ...]
    probabilities: np.ndarray
    log_evidence: float

    def scenario(self, observations, *, periods, innovation=(0., 0., 0.)):
        paths = [m.solve().scenario(observations, periods=periods, innovation=innovation)
                 for m in self.models]
        return np.average(paths, axis=0, weights=self.probabilities)


def fit_grid(observations, candidates, *, prior=None):
    """Exact posterior over a finite declared model space, before any evaluation data."""
    y, models = _sample(observations), tuple(candidates)
    if not models or len(set(models)) != len(models):
        raise ValueError("Expected distinct candidate models")
    mass = np.ones(len(models)) if prior is None else _array(prior, "prior")
    if mass.shape != (len(models),) or min(mass) <= 0:
        raise ValueError("Expected positive prior weights")
    ll = [m.solve().kalman(y).llf for m in models]
    log_joint = np.array(ll) + np.log(mass) - logsumexp(np.log(mass))
    evidence = logsumexp(log_joint)
    if not np.isfinite(evidence):
        raise ArithmeticError("Nonfinite model evidence")
    return Posterior(models, np.exp(log_joint-evidence), float(evidence))


def compare_forecasts(observations, *, train, candidates, prior=None):
    """Fixed parameter weights and VAR coefficients. Update only states and lagged values."""
    y = _sample(observations)
    if type(train) is not int or not 6 <= train < len(y):
        raise ValueError("Expected training observations and later measurements")
    fit = fit_grid(y[:train], candidates, prior=prior)
    x = np.column_stack([np.ones(len(y)-1), y[:-1]])
    coef, _, rank, _ = np.linalg.lstsq(x[:train-1], y[1:train], rcond=None)
    if rank != 4:
        raise ValueError("Rank-deficient VAR(1) design")
    baseline = x[train-1:] @ coef
    means, variances = [], []
    for candidate in fit.models:
        filtered = candidate.solve().kalman(y)
        means.append(filtered.forecasts[:, train:].T)
        variances.append(np.diagonal(filtered.forecasts_error_cov[:, :, train:], axis1=0, axis2=1))
    means, sd = np.asarray(means), np.sqrt(variances)
    weights = fit.probabilities
    model = np.average(means, weights=weights, axis=0)
    # Invert each marginal predictive mixture without substituting a single Gaussian.
    def quantile(q):
        left, right = (means-8*sd).min(axis=0), (means+8*sd).max(axis=0)
        for _ in range(48):
            mid = .5*(left+right)
            move = np.average(ndtr((mid-means)/sd), axis=0, weights=weights) < q
            left, right = np.where(move, mid, left), np.where(move, right, mid)
        return .5*(left+right)

    return fit, dict(structural=model, var=baseline, lower=quantile(.05), upper=quantile(.95))


def quarterly_panel(rows, *, start, end, cutoff):
    """Freeze each quarter at first joint availability under the provider clock.

    Growth uses both quarters at the same vintage to handle changes of base.
    Inputs are PCEC96, PCEPI and FEDFUNDS monthly level series.
    """
    stop = instant(cutoff)
    periods = pd.period_range(start, end, freq="Q")
    names = ("PCEC96", "PCEPI", "FEDFUNDS")
    groups = {}
    units = {}
    for row in rows:
        if row.series in names and row.known <= stop:
            if row.unit != units.setdefault(row.series, row.unit):
                raise ValueError("Inconsistent observation units")
            groups.setdefault((row.series, row.period), []).append(row)
    if not len(periods):
        raise ValueError("Empty quarterly window")
    records = []
    for quarter in periods:
        months = pd.period_range((quarter-1).start_time, quarter.end_time, freq="M")
        keys = [(series, month.start_time.date()) for series in names for month in
                (months if series != "FEDFUNDS" else months[3:])]
        # Later vintages can fill an initial missing observation. Test each
        # release until a complete, simultaneously valid information set exists.
        candidates = [r for k in keys for r in groups.get(k, ())]
        dates = sorted({r.known for r in candidates})
        for stamp in dates:
            values = vintage(candidates, stamp)
            if all(k in values and values[k].value is not None for k in keys):
                break
        else:
            raise ValueError(f"Missing joint vintage at {quarter}")
        if stamp.date() <= quarter.end_time.date() or (records and stamp <= records[-1]["known"]):
            raise ValueError("Need strictly ordered quarter releases")
        x = np.array([values[k].value for k in keys])
        if min(x[:12]) <= 0:
            raise ValueError("Growth needs positive levels")
        averages = x[:12].reshape(2, 2, 3).mean(axis=2)
        growth = 400*np.log(averages[:, 1]/averages[:, 0])
        records.append(dict(known=stamp, consumption_growth=growth[0],
                            inflation=growth[1], funds_rate=x[12:].mean()))
    return pd.DataFrame(records, index=periods)


def us_nk(root, *, as_of):
    """Build one US reference posterior and a retrospective first-joint-release exercise."""
    from ..econometrics import block_mean_interval
    from .us_macro import _series

    directory = Path(root)
    if (directory / "expansion/macro_sec").is_dir():
        directory = directory / "expansion/macro_sec"
    archive, sources = [], {}
    for name, unit in [("PCEC96", "chained billion USD SAAR"), ("PCEPI", "index"),
                       ("FEDFUNDS", "annual percent")]:
        rows, sources[name] = _series(directory, name, unit, instant(as_of))
        archive.extend(rows)
    received = max(instant(item["ingested_at"]) for item in sources.values())
    cutoff = "2025-03-31T23:59:59Z"
    panel = quarterly_panel(archive, start="2010Q2", end="2024Q4", cutoff=cutoff)
    n = len(panel.loc[:"2018Q4"])
    y = panel[list(OBSERVABLES)].to_numpy()
    # Product prior over interpretable finite alternatives, with fixed policy rule.
    grid = [(.5, .9), (.25, .75), (.5, .95)] + [(.025, .1, .35, 1.)]*3
    points = np.asarray(list(product(*grid)))
    candidates = [NK(persistence=p[:3], scale=p[3:]) for p in points]
    fit, scores = compare_forecasts(y, train=n, candidates=candidates)
    w = fit.probabilities
    mean = w @ points
    covariance = ((points-mean).T*w) @ (points-mean)
    mode = candidates[int(w.argmax())]
    solution = mode.solve()
    check = conditioning_error(solution, y[:n])
    irf = impulse_error(solution)
    if max(*check.values(), irf) > 1e-8:
        raise ArithmeticError("NK reference checks failed")
    names = [f"{key}_{shock}" for key in ("persistence", "scale") for shock in SHOCKS]
    pieces, residuals, _ = solution.historical(y[:n])
    origin = panel.known.iloc[n-1]
    keys = list(OBSERVABLES)
    measured = y[n:]
    losses = abs(scores["structural"]-measured)
    var = abs(scores["var"]-measured)
    cover = (scores["lower"] <= measured) & (measured <= scores["upper"])
    metrics = {key: dict(mae=float(losses[:, j].mean()), var_mae=float(var[:, j].mean()),
                        paired=block_mean_interval(pd.Series(losses[:, j]-var[:, j],
                            index=panel.index[n:]), block=4, seed=2300+j),
                        coverage=float(cover[:, j].mean()))
               for j, key in enumerate(keys)}
    forecasts = [dict(target=str(period), origin=panel.known.iloc[n+i-1].isoformat(),
                      known=panel.known.iloc[n+i].isoformat(), actual=measured[i].tolist(),
                      **{k: v[i].tolist() for k, v in scores.items()})
                 for i, period in enumerate(panel.index[n:])]
    # A 25 annualized bp rule innovation corresponds to .0625 quarterly points.
    base = fit.scenario(y[:n], periods=8)
    shift = fit.scenario(y[:n], periods=8, innovation=(0., 0., .0625)) - base
    # A wider prior support is a sensitivity calculation on training data only.
    # Keep the primary predictive comparison fixed even when the mode is on a boundary.
    support = [(.2, .6, .95)]*3 + [(.01, .1, .5, 1.5)]*3
    wide = np.asarray(list(product(*support)))
    alternate = fit_grid(y[:n], [NK(persistence=r[:3], scale=r[3:]) for r in wide])
    sensitivity = dict(grid=support, mean=(alternate.probabilities @ wide).tolist(),
                       effective_points=float(1/(alternate.probabilities @ alternate.probabilities)))
    frozen = [(str(q), t.isoformat(), *row) for q, t, row in
              zip(panel.index[:n], panel.known.iloc[:n], y[:n], strict=True)]
    digest = sha256(json.dumps(frozen, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return dict(available_at=received.isoformat(), sources=sources, cutoff=cutoff,
                parameters=dict(order=names, mode=asdict(mode), mean=mean.tolist(),
                                grid=grid, probabilities=w.tolist(), train_through="2018Q4",
                                last_release=origin.isoformat(), training_sha256=digest),
                covariance=covariance.tolist(),
                diagnostics=dict(roots=mode.roots().tolist(), point_count=len(w),
                                 effective_points=float(1/(w@w)), identification=identification(mode),
                                 log_evidence=fit.log_evidence, impulse_error=irf, dense=check,
                                 support_sensitivity=sensitivity,
                                 final_training_contributions=pieces[-1].tolist(),
                                 final_training_residual=residuals[-1].tolist(),
                                 policy_shift=shift.tolist()),
                validation=dict(order=keys, train=n, n=len(forecasts), metrics=metrics,
                                forecasts=forecasts))
