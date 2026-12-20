"""CE14. Freeze parameter uncertainty, update filtered states and score paired GDP decisions."""
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.linalg import toeplitz
from scipy.special import logsumexp

from ..datasets.macro import Observation, vintage
from ..datasets.models import instant
from ..econometrics import autoregression, block_mean_interval
from .estimation import PRIORS, RBC, fit_prefixes, provenance
from .julia_bridge import _encode
from .measurement import rbc_systems
from .structural import require
from .structural_study import FIRST, LAST, _releases
from .study import END, TARGET, UNITS

TRAIN = 16
MODELS = ("rbc", "regularized", "ar")
POLICY = dict(reference=2., curvature=2., friction=.1, limit=1.)
TOL = 1e-8


def synthetic_archive():
    """A reduced-form DGP with delayed revisions. Truth stays out of estimation."""
    seed = 1401
    rng = np.random.default_rng(seed)
    growth, rows = 2., []
    for q in pd.period_range(FIRST, LAST, freq="Q"):
        growth = 2 + .45*(growth-2) + 1.4*rng.normal()
        clock = (q+1).start_time.tz_localize("UTC")+pd.Timedelta(days=25)
        update = clock+pd.Timedelta(days=32)
        first = Observation(TARGET, q.start_time.date(), growth, UNITS[TARGET], clock, clock,
                            "2025-04-01T00:00Z", "original", "synthetic", update)
        rows.extend((first, replace(first, value=growth+.5*rng.normal(), release=update,
                                    available=update, valid_until=None, revision="revised")))
    return rows, dict(kind="synthetic", seed=seed, ar_slope=.45, mean=2., sd=1.4, revision_sd=.5)


def _identification(systems, y, fits):
    """Audit the training likelihood by diagonalizing each stationary observation covariance."""
    ll = np.empty((len(systems), len(RBC.sds)))
    for i, system in enumerate(systems):
        covariance = toeplitz(system.cross_covariances(len(y)) @ system.design)
        eigenvalues, basis = np.linalg.eigh(covariance)
        diagonal = eigenvalues[:, None]*RBC.sds**2 + system.noise_sd**2
        projection = basis.T @ (y-system.drift)
        ll[i] = -.5*np.sum(np.log(2*np.pi*diagonal)+projection[:, None]**2/diagonal, axis=0)
    profile = pd.DataFrame(dict(rho=RBC.rhos, sd=RBC.sds[ll.argmax(axis=1)],
                                log_likelihood=ll.max(axis=1))).set_index("rho")
    profile["drop"] = ll.max()-profile.log_likelihood
    support = profile.index[profile["drop"] <= 2.]
    errors = []
    for prior, fit in fits.items():
        joint = ll+RBC.log_prior(prior, 1)
        evidence = logsumexp(joint)
        errors.extend([abs(evidence-fit.summary["log_evidence"]),
                       np.max(abs(np.exp(joint-evidence)-fit.mass))])
        profile[prior+"_mass"] = fit.mass.sum(axis=1)
    require(max(errors) < TOL, "Training likelihood or frozen weights mismatch")

    # CE6's variance and first lag cannot identify all three parameters with free noise.
    index = np.flatnonzero(np.isclose(RBC.rhos, .6)).item()
    a = systems[index]
    b = systems[np.flatnonzero(np.isclose(RBC.rhos, .3)).item()]
    def signal(system):
        return system.cross_covariances(3) @ system.design

    # Jacobian of (variance, lag one) with respect to rho, log sd and log noise.
    left, right = systems[index-1], systems[index+1]
    slope = .006**2*(signal(right)-signal(left))/(right.rho-left.rho)
    moments = signal(a)*.006**2
    jacobian = np.column_stack([slope[:2], 2*moments[:2], [2*a.noise_sd**2, 0.]])
    fixed_rank = int(np.linalg.matrix_rank(jacobian[:, :2]))
    free_rank = int(np.linalg.matrix_rank(jacobian))
    require(fixed_rank == free_rank == 2, "Unexpected moment rank")
    moments[0] += a.noise_sd**2
    alternative = signal(b)
    sd2 = moments[1]/alternative[1]
    noise2 = moments[0]-sd2*alternative[0]
    require(sd2 > 0 and noise2 > 0 and a.rho != b.rho, "No admissible alternative")
    rival = sd2*alternative
    rival[0] += noise2
    diff = abs(moments-rival)
    require(diff[:2].max() < TOL and diff[2] > .01, "Invalid two-moment counterexample")
    identification = dict(dense_error=max(errors), profile_drop=2., rho_min=support.min(),
                          rho_max=support.max(), rho_count=len(support),
                          prior_shift=fits["regularized"].summary["rho"]-fits["flat"].summary["rho"],
                          moment_order=["variance", "lag1", "lag2"],
                          jacobian=jacobian.tolist(), fixed_rank=fixed_rank, free_rank=free_rank,
                          anchor=dict(rho=a.rho, sd=.006, noise=a.noise_sd, moments=moments.tolist()),
                          alternative=dict(rho=b.rho, sd=np.sqrt(sd2), noise=np.sqrt(noise2),
                                           moments=rival.tolist()))
    return identification, profile


def _freeze(train, systems, model_hash):
    """Only this prefix can determine AR coefficients or the two mixtures over (rho, sd)."""
    require(train.index.equals(pd.period_range(FIRST, periods=TRAIN, freq="Q")), "Wrong training prefix")
    ar = autoregression(train.value)
    intercept, slope = ar.coefficients.loc[["const", "L1.value"], "value"]
    y = train.log_growth.to_numpy()
    fits = next(fit_prefixes(RBC, systems, y, [TRAIN]))
    diagnostics, profile = _identification(systems, y, fits)
    weights = pd.DataFrame({k: fit.mass.ravel() for k, fit in fits.items()},
                           index=pd.MultiIndex.from_product([RBC.rhos, RBC.sds], names=["rho", "sd"]))
    freeze = dict(train=TRAIN, through=str(train.index[-1]), frozen_at=train.known.iloc[-1].isoformat(),
                  prefix_sha256=train.prefix_sha256.iloc[-1], model_sha256=model_hash,
                  weights_sha256=sha256(weights.to_numpy(dtype="<f8").tobytes()).hexdigest(),
                  ar=dict(intercept=intercept, slope=slope, stable=bool(ar.stable)),
                  grid=asdict(RBC), priors=PRIORS, policy=POLICY.copy(), primary=["rbc", "ar"],
                  first_target=str(FIRST+TRAIN+1), last_target=str(LAST), target=TARGET,
                  target_vintage="first numeric", horizon=1, block=4, draws=2000, seed=1402)
    freeze["sha256"] = sha256(_encode(freeze)).hexdigest()
    return freeze, fits, diagnostics, profile, weights


def _filter(systems, y):
    """Batch the CE6 forward update over scales, without recomputing any likelihood weights."""
    f = np.stack([s.transition for s in systems])[:, None]
    h, b = systems[0].design, systems[0].selection
    mu, noise = systems[0].drift, systems[0].noise_sd**2
    scale = RBC.sds[:, None, None]**2
    covariance = np.stack([s.stationary for s in systems])[:, None]*scale
    shock = scale*np.outer(b, b)
    state = np.zeros(covariance.shape[:-1])
    for value in y:
        cross = covariance @ h
        variance = noise+cross @ h
        gain = cross/variance[..., None]
        filtered = state+gain*(value-mu-state @ h)[..., None]
        posterior = covariance-gain[..., None]*cross[..., None, :]
        state = (f @ filtered[..., None])[..., 0]
        covariance = f @ posterior @ f.swapaxes(-2, -1)+shock
        yield filtered, mu+state @ h, noise+(covariance @ h) @ h


def _choose(growth, policy):
    """Optimize one bounded action relative to a fresh zero allocation each quarter."""
    x = np.asarray(growth)-policy["reference"]
    k, fee, limit = policy["curvature"], policy["friction"], policy["limit"]
    action = np.sign(x)*np.minimum(limit, np.maximum(abs(x)-fee, 0.)/k)
    marginal = x-k*action
    # KKT: test both feasible directions, including both one-sided derivatives at zero.
    increase = np.where(action < limit, marginal-np.where(action < 0, -fee, fee), 0.)
    decrease = np.where(action > -limit, -marginal+np.where(action > 0, fee, -fee), 0.)
    error = max(increase.max(initial=0.), decrease.max(initial=0.))
    require(np.isfinite(x).all() and np.all(abs(action) <= limit) and error < TOL, "Invalid decision")
    return action, .5*k*action**2+fee*abs(action), error


def _forecast(history, systems, freeze, fits):
    rows, errors = [], []
    for t, (state, mean, var) in enumerate(_filter(systems, history.log_growth), 1):
        if t == TRAIN:
            check = fits["flat"]
            errors.extend([np.max(abs(mean-check.means)), np.max(abs(var-check.variances))])
        if t <= TRAIN:
            continue
        origin = history.iloc[t-1]
        require(np.isfinite([mean, var]).all() and var.min() > 0, "Invalid one-step distribution")
        component = 100*np.expm1(mean/100+var/20000)
        mass = fits["flat"].mass
        capital, technology, lag = np.sum(state*mass[..., None], axis=(0, 1))
        rows.append(dict(quarter=origin.name+1, through=origin.name, as_of=origin.known,
                         prefix_sha256=origin.prefix_sha256, freeze_sha256=freeze["sha256"],
                         capital=capital, technology=technology, lagged_output=lag,
                         rbc=np.sum(mass*component), regularized=np.sum(fits["regularized"].mass*component),
                         ar=freeze["ar"]["intercept"]+freeze["ar"]["slope"]*origin.value))
    require(max(errors) < TOL, "Forward pass disagrees with CE6")
    frame = pd.DataFrame(rows).set_index("quarter")
    require((frame.as_of > instant(freeze["frozen_at"])).all(), "Fit overlaps evaluation")
    checks = dict(filter_error=max(errors), decision_error=0.)
    for name in MODELS:
        action, cost, error = _choose(frame[name], freeze["policy"])
        frame[name+"_action"], frame[name+"_cost"] = action, cost
        checks["decision_error"] = max(checks["decision_error"], error)
    return frame, checks


def _score(forecasts, outcomes, freeze):
    """Price all three precommitted actions on one common loss calendar."""
    require(forecasts.index.equals(pd.period_range(freeze["first_target"], periods=len(forecasts), freq="Q"))
            and forecasts.freeze_sha256.eq(freeze["sha256"]).all()
            and forecasts.through.tolist() == list(forecasts.index-1)
            and outcomes.index.equals(forecasts.index[:len(outcomes)])
            and len(forecasts)-len(outcomes) in (0, 1), "Mismatched score calendar")
    s = forecasts.join(outcomes, how="inner", validate="one_to_one")
    require(((s.as_of < s.known) & (s.known <= s.loss_at)).all(), "Wrong vintage or score clock")
    metrics = dict(n=len(s), pending=len(forecasts)-len(s))
    actual = s.actual.to_numpy()
    require(np.isfinite(actual).all() and np.all(actual > -100), "Invalid GDP outcome")
    policy = freeze["policy"]
    oracle, cost, _ = _choose(actual, policy)
    s["oracle"] = oracle*(actual-policy["reference"])-cost
    fit, welfare = {}, dict(fixed=0., oracle=s.oracle.mean())
    for model in MODELS:
        error = s[model]-actual
        gross = s[model+"_action"]*(actual-policy["reference"])
        net = gross-s[model+"_cost"]
        regret = s.oracle-net
        require((regret >= -TOL).all() and np.isfinite([error, net, regret]).all(), "Invalid regret")
        s[model+"_error"], s[model+"_gross"], s[model+"_net"], s[model+"_regret"] = error, gross, net, regret
        fit[model] = dict(mae=error.abs().mean(), rmse=np.sqrt(error.pow(2).mean()))
        welfare[model] = dict(gross=gross.mean(), cost=s[model+"_cost"].mean(),
                              net=net.mean(), regret=regret.mean())
    s["mae_gap"] = s.rbc_error.abs()-s.ar_error.abs()
    s["net_gap"] = s.rbc_net-s.ar_net
    if s.empty:
        return s, metrics
    for group, name in ((fit, "mae_gap"), (welfare, "net_gap")):
        group[name] = block_mean_interval(s[name], block=freeze["block"], draws=freeze["draws"],
                                          seed=freeze["seed"]) if len(s) > freeze["block"] else None
    return s, dict(**metrics, fit=fit, welfare=welfare)


def _stress(forecasts, outcomes, rows, cutoff, freeze):
    """Never substitute first releases or compress an incomplete revised calendar."""
    latest = vintage(rows, cutoff)
    records = []
    for q in outcomes.index:
        row = latest.get((TARGET, q.start_time.date()))
        if row is None or row.value is None:
            records.append(dict(status="absent" if row is None else "withdrawn"))
        else:
            records.append(dict(status="available", known=row.known, revision=row.revision,
                                source=row.source, actual=row.value, loss_at=cutoff))
    labels = pd.DataFrame(records, index=outcomes.index) if records else outcomes.assign(status="available")
    missing = sum(r["status"] != "available" for r in records)
    if missing:
        return labels, dict(n=0, missing=missing, expected=len(labels), status="incomplete")
    result, metrics = _score(forecasts, labels, freeze)
    result["revision_change"] = labels.actual-outcomes.actual
    return result, dict(**metrics, missing=0, status="complete", changed=int(result.revision_change.ne(0).sum()))


def empirical_validation_study(rows, source, *, as_of=END, **runtime):
    """Forecast first releases. Revisions enter only a separately labelled retrospective stress."""
    cutoff = instant(as_of)
    require(cutoff <= instant(END), "Cutoff beyond the study window")
    rows = [r for r in rows if FIRST.start_time.date() <= r.period <= LAST.end_time.date() and r.known <= cutoff]
    releases = _releases(rows, cutoff)
    require(len(releases) > TRAIN, "Need training and a subsequent release for the first forecast")
    report, systems = rbc_systems(RBC.rhos, **runtime)
    start = perf_counter()
    freeze, fits, identification, profile, weights = _freeze(
        releases.iloc[:TRAIN], systems, report["snapshot_sha256"])
    history = releases.iloc[:-1] if releases.index[-1] == LAST else releases
    forecasts, checks = _forecast(history, systems, freeze, fits)
    labels = releases.iloc[TRAIN+1:][["known", "revision", "source", "value"]].rename(columns={"value": "actual"})
    labels["loss_at"] = labels.known
    scores, primary = _score(forecasts, labels, freeze)
    revisions, stress = _stress(forecasts, labels, rows, cutoff, freeze)
    summary = dict(source=source, **provenance(), as_of=cutoff.isoformat(), unit=UNITS[TARGET],
                   measure="P", clock="provider availability", freeze=freeze, rbc=report,
                   posteriors={k: f.summary for k, f in fits.items()}, identification=identification,
                   checks=checks, tolerance=TOL, primary=primary, latest_visible_stress=stress,
                   welfare="synthetic one-period utility", python_study_seconds=perf_counter()-start)
    root = Path(__file__).parent
    for f in ("empirical_validation.py", "structural_study.py", "study.py", "nowcast.py",
              "../datasets/macro.py", "../econometrics/evaluation.py", "../econometrics/timeseries.py"):
        summary["sources"][f] = sha256((root/f).read_bytes()).hexdigest()
    return summary, dict(releases=releases, profile=profile, weights=weights, forecasts=forecasts,
                         scores=scores, revisions=revisions)
