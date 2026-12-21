"""Phase 44. Estimation from contributions on a caller-frozen sample."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, least_squares
from scipy.special import logsumexp
from scipy.stats import chi2
from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.stats.diagnostic import breaks_cusumolsresid

from .evaluation import _bartlett


def _array(x, dim):
    a = np.asarray(x)
    if a.ndim != dim or not a.size or a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("Expected finite numeric observations of the specified dimension")
    return a.astype(float)


def _positive(a, size):
    w = _array(a, 2)
    if w.shape != (size, size) or not np.allclose(w, w.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Expected symmetric weight matrix")
    try:
        return np.linalg.cholesky(w).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("Need positive definite weights with identified moments") from exc


@dataclass(frozen=True)
class Estimate:
    params: np.ndarray
    covariance: np.ndarray | None
    diagnostics: dict

    def delta(self, function, jacobian):
        """Return mapped quantities and first-order covariance at an interior estimate."""
        if self.covariance is None:
            raise ValueError("Regular local inference unavailable")
        x = _array(function(self.params), 1)
        d = _array(jacobian(self.params), 2)
        if d.shape != (len(x), len(self.params)):
            raise ValueError("Mismatched derivative")
        return x, d @ self.covariance @ d.T


def _meat(values, lags, clusters):
    n = len(values)
    if type(lags) is not int or not 0 <= lags < n:
        raise ValueError("Invalid HAC lag")
    if clusters is None:
        return _bartlett(values, lags)
    index = pd.Index(clusters)
    if lags or len(index) != n or index.hasnans or index.nunique() < 2:
        raise ValueError("Choose HAC or complete independent clusters")
    sums = pd.DataFrame(values-values.mean(axis=0)).groupby(index, observed=True).sum().to_numpy()
    return sums.T @ sums / n


def _fit(residuals, initial, bounds):
    """Give TRF room to leave an active start and withhold inference at numerical boundaries."""
    low, high = (bounds.lb, bounds.ub) if isinstance(bounds, Bounds) else bounds
    low, high = (np.broadcast_to(np.asarray(side, dtype=float), initial.shape) for side in (low, high))
    if not np.all((low < high) & (low <= initial) & (initial <= high)):
        raise ValueError("Infeasible starting point or bounds")
    slack = np.minimum(1e-5*np.maximum(1., abs(initial)), (high-low)/4)
    start = np.clip(initial, low+slack, high-slack)
    # A change of common units must not make the gradient arbitrarily small.
    # A single factor preserves relative moment weights, including in two-step GMM.
    probe = least_squares(residuals, start, bounds=(low, high), jac="3-point", max_nfev=1)
    scale = max(abs(probe.fun).max(), abs(probe.jac).max()) or 1.
    fit = least_squares(lambda p: residuals(p)/scale, start, bounds=(low, high), jac="3-point",
                        ftol=None, gtol=1e-13, xtol=1e-13)
    if not fit.success or not np.isfinite(fit.optimality) or fit.optimality > 1e-7:
        raise ValueError(f"Unreliable minimum (optimality {fit.optimality}): {fit.message}")
    near = np.minimum(fit.x-low, high-fit.x) <= 1e-6*np.maximum(1., abs(fit.x))
    # The sandwich, simulation distance and J statistic use original units.
    fit.fun *= scale
    fit.jac *= scale
    return fit, bool(fit.active_mask.any() or near.any())


def moments(contributions, start, *, bounds=(-np.inf, np.inf), weight=None,
            efficient=False, lags=0, clusters=None, weak_ratio=1e-6):
    """Nonlinear GMM. Each callback returns the same ordered n by m array at every call."""
    x = _array(start, 1)
    n, m = _array(contributions(x), 2).shape
    if not len(x) <= m < n or not 0 < weak_ratio < 1:
        raise ValueError("Require parameters <= moments < observations and a valid rank threshold")

    def sample(theta):
        values = _array(contributions(theta), 2)
        if values.shape != (n, m):
            raise ValueError("Moment sample changed during estimation")
        return values

    def solve(initial, weights):
        root = _positive(weights, m)
        fit, bound = _fit(lambda t: root @ sample(t).mean(axis=0), initial, bounds)
        return fit, root, bound

    fit, root, bound = solve(x, np.eye(m) if weight is None else weight)
    if efficient:
        meat = _meat(sample(fit.x), lags, clusters)
        _positive(meat, m)
        fit, root, bound = solve(fit.x, np.linalg.solve(meat, np.eye(m)))
    # Jacobian of whitened moments. SVD avoids squaring the condition number.
    u, d, vt = np.linalg.svd(fit.jac, full_matrices=False)
    ratio = float(d[-1]/d[0]) if d[0] else 0.
    regular = bool(ratio > weak_ratio and not bound and d[-1] > 1e-10)
    meat = _meat(sample(fit.x), lags, clusters)
    cov = None
    if regular:
        influence = (vt.T/d) @ u.T @ root
        cov = influence @ meat @ influence.T/n
    criterion = float(n * fit.fun @ fit.fun)
    return Estimate(fit.x, cov, dict(n=n, criterion=criterion, optimality=float(fit.optimality),
                    singular_values=d.tolist(), relative_rank=ratio, boundary=bound, regular=regular,
                    j_pvalue=float(chi2.sf(criterion, m-len(x))) if efficient and m > len(x) and regular else None))


def simulated(observed, simulate, auxiliary, start, *, draws=20, seed=0, **options):
    """Match observation-level auxiliary statistics using common random numbers.

    Each independent simulation supplies n aligned rows and an independent stream.
    Their average is subtracted before HAC or iid covariance estimation.
    """
    if type(draws) is not int or draws < 1:
        raise ValueError("Expected positive simulation count")
    target = _array(auxiliary(observed), 2)
    streams = np.random.SeedSequence(seed).spawn(draws)

    def conditions(theta):
        total = np.zeros_like(target)
        for stream in streams:
            z = _array(auxiliary(simulate(theta, len(target), np.random.default_rng(stream))), 2)
            if z.shape != target.shape:
                raise ValueError("Unaligned simulated moments")
            total += z
        return target-total/draws

    return moments(conditions, start, **options)


def likelihood(log_density, start, *, maxiter=500):
    """Independent log likelihood contributions. Covariance uses observed information."""
    initial = _array(start, 1)
    n = len(_array(log_density(initial), 1))
    if n <= len(initial):
        raise ValueError("Insufficient observations")

    class Model(GenericLikelihoodModel):
        def loglikeobs(self, params):
            y = _array(log_density(params), 1)
            if len(y) != n:
                raise ValueError("Likelihood sample changed")
            return y

        def loglike(self, params):
            return self.loglikeobs(params).sum()

    model = Model(np.zeros(n), extra_params_names=[f"x{i}" for i in range(len(initial))])
    fit = model.fit(start_params=initial, method="bfgs", maxiter=maxiter, disp=False, gtol=1e-8)
    if not fit.mle_retvals["converged"]:
        raise ValueError("Likelihood optimization failed")
    info = -model.hessian(fit.params)
    eigenvalues = np.linalg.eigvalsh(info)
    regular = bool(eigenvalues[0] > max(1e-9, eigenvalues[-1]*1e-8))
    return Estimate(fit.params, np.linalg.inv(info) if regular else None,
                    dict(n=n, regular=regular, eigenvalues=eigenvalues.tolist(), log_likelihood=float(fit.llf)))


def posterior(nodes, log_likelihood, log_prior_mass):
    """Finite prior support, including quadrature weights where appropriate."""
    x = _array(nodes, 2)
    ll, prior = _array(log_likelihood, 1), _array(log_prior_mass, 1)
    if ll.shape != prior.shape or len(x) != len(ll) or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Expected one likelihood and prior per distinct node")
    log_joint = ll + (prior-logsumexp(prior))
    log_evidence = logsumexp(log_joint)
    mass = np.exp(log_joint-log_evidence)
    mean = mass @ x
    covariance = ((x-mean).T * mass) @ (x-mean)
    return Estimate(mean, covariance, dict(log_evidence=float(log_evidence), weights=mass.tolist(),
                    effective_nodes=float(1/(mass @ mass)), max_mass=float(mass.max())))


def stability(residuals, *, regressors):
    """OLS CUSUM for a constant coefficient null and ordered residuals."""
    e = _array(residuals, 1)
    if type(regressors) is not int or not 0 < regressors < len(e) or np.ptp(e) == 0:
        raise ValueError("Invalid residuals or degrees of freedom")
    statistic, pvalue, _ = breaks_cusumolsresid(e, ddof=regressors)
    return dict(statistic=float(statistic), pvalue=float(pvalue))


def cohort_effects(outcomes, treatment, *, as_of, min_group=2):
    """Group-time ATT with a common t=g-1 base and not-yet-treated controls.

    Rows are equally spaced observation times. Columns are independent units.
    Missing observations are excluded pairwise. Treatment is absorbing.
    """
    if (not isinstance(outcomes, pd.DataFrame) or not outcomes.index.is_unique
            or not outcomes.index.is_monotonic_increasing or not outcomes.columns.is_unique
            or not isinstance(treatment, pd.Series) or not treatment.index.equals(outcomes.columns)
            or as_of not in outcomes.index or type(min_group) is not int or min_group < 2):
        raise ValueError("Invalid panel or adoption calendar")
    data = outcomes.loc[:as_of]
    if not treatment.dropna().isin(outcomes.index).all():
        raise ValueError("Adoption outside calendar")
    rows = []
    for i, g in enumerate(data.index):
        cohort = treatment.eq(g).fillna(False)
        if not i or not cohort.any():
            continue
        for t in data.index[i:]:
            change = (data.loc[t]-data.iloc[i-1]).dropna()
            treated = change[cohort.loc[change.index]]
            eligible = treatment.isna() | treatment.gt(t)
            controls = change[eligible.loc[change.index]]
            if min(len(treated), len(controls)) < min_group:
                continue
            _array(treated, 1)
            _array(controls, 1)
            rows.append((g, t, len(treated), len(controls), treated.mean()-controls.mean(),
                         np.sqrt(treated.var()/len(treated)+controls.var()/len(controls))))
    return pd.DataFrame(rows, columns=["cohort", "time", "treated", "controls", "att", "se"])


def indirect(observed, simulate, auxiliary, start, *, covariance, draws=100, seed=0, bounds=(-np.inf, np.inf)):
    """Match auxiliary estimates. Supply their sampling covariance at the data sample size."""
    target = _array(auxiliary(observed), 1)
    p = _array(start, 1)
    if len(p) > len(target) or type(draws) is not int or draws < 2:
        raise ValueError("Need sufficient auxiliary statistics and independent draws")
    root = _positive(covariance, len(target))
    streams = np.random.SeedSequence(seed).spawn(draws)

    def estimates(theta):
        stats = np.stack([_array(auxiliary(simulate(theta, len(observed), np.random.default_rng(s))), 1)
                          for s in streams])
        if stats.shape != (draws, len(target)):
            raise ValueError("Auxiliary statistic changed dimension")
        return stats

    whitening = np.linalg.inv(root.T)
    result, bound = _fit(lambda t: whitening @ (target-estimates(t).mean(axis=0)), p, bounds)
    jac = result.jac
    singular = np.linalg.svd(jac, compute_uv=False)
    regular = bool(not bound and singular[-1] > max(1e-10, 1e-6*singular[0]))
    cov = None
    mc = np.atleast_2d(np.cov(estimates(result.x).T))/draws
    if regular:
        influence = np.linalg.pinv(jac) @ whitening
        cov = influence @ (np.asarray(covariance)+mc) @ influence.T
    return Estimate(result.x, cov, dict(regular=regular, boundary=bound, optimality=float(result.optimality),
                                        simulation_covariance=mc.tolist(),
                                        distance=float(result.fun @ result.fun)))


def ar_test(y, exposure, instruments, *, null, controls=None, robust=True):
    """Anderson–Rubin test for one coefficient using a reduced-form exclusion test."""
    from statsmodels.api import OLS
    response, x, z = _array(y, 1), _array(exposure, 1), _array(instruments, 2)
    n, q = z.shape
    if len(response) != n or len(x) != n or not np.isfinite(null):
        raise ValueError("Unaligned sample or nonfinite null")
    regressors = [np.ones(n)]
    if controls is not None:
        regressors.append(_array(controls, 2))
    design = np.column_stack([*regressors, z])
    if np.linalg.matrix_rank(design) != design.shape[1] or n <= design.shape[1]:
        raise ValueError("Redundant instruments or insufficient observations")
    fit = OLS(response-null*x, design).fit(cov_type="HC1" if robust else "nonrobust")
    _positive(fit.cov_params()[-q:, -q:], q)
    test = fit.f_test(np.eye(design.shape[1])[-q:])
    return dict(statistic=float(test.fvalue), pvalue=float(test.pvalue), restrictions=q,
                inference="asymptotic HC1" if robust else "iid Gaussian")
