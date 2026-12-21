"""Reusable CE14 posterior. Fit on a release prefix, then filter later releases under fixed weights."""
from dataclasses import asdict

import numpy as np
import pandas as pd

from ..datasets.models import instant
from . import measurement
from .empirical_validation import _filter, _identification
from .estimation import PRIORS, RBC, Posterior, fit_prefixes, provenance
from .reference import Snapshot, _snapshot, _sources, calibrate
from .structural import array, require
from .structural_study import FIRST, LAST, _releases
from .study import END, TARGET


def _systems(snapshot):
    return [measurement._system(snapshot.parameters, row) for row in snapshot.solution]


# Pinned economic prefix of the CE14 first-release fit, independent of later revisions.
_CE14 = "36168c475f34968af3751ace068bbc3d08ad03bed005aa5f0c9a16f424c1f9a3"


def _calendar(window):
    if window is None:
        return FIRST, LAST
    require(isinstance(window, (list, tuple)) and len(window) == 2, "Expected quarterly window")
    first, last = (pd.Period(q, freq="Q") for q in window)
    require(first < last and list(window) == [str(first), str(last)], "Invalid quarterly window")
    return first, last


def _covariance(mass):
    pairs = np.stack(np.meshgrid(RBC.rhos, RBC.sds, indexing="ij"), axis=-1).reshape(-1, 2)
    centered = pairs - mass.ravel() @ pairs
    return ((centered.T * mass.ravel()) @ centered).tolist()


def _history(rows, as_of, window=None):
    cutoff = instant(as_of)
    first, last = _calendar(window)
    require(window is not None or cutoff <= instant(END), "Outside the CE14 study window")
    visible = [r for r in rows if r.series == TARGET and r.known <= cutoff]
    return _releases(visible, cutoff, first=first, last=last)


def estimate(snapshot: Snapshot, rows, *, as_of, available_at=None, window=None):
    """Refit both CE6 priors on ALL eligible first releases. Never carry old posterior mass forward."""
    snapshot.check(as_of=as_of, name="rbc")
    issued = instant(as_of if available_at is None else available_at)
    require(issued >= instant(as_of), "Estimate available before cutoff")
    if window is None:
        window = snapshot.card.get("window")
    train = _history(rows, as_of, window)
    y = train.log_growth.to_numpy()
    systems = _systems(snapshot)
    fits = next(fit_prefixes(RBC, systems, y, [len(y)]))
    identification, _ = _identification(systems, y, fits)
    last = train.iloc[-1]
    source = train.source.str.split(":").str[0].unique().tolist()
    official = (window is None and source == ["FRED"] and last.prefix_sha256 == _CE14
                and snapshot.parameters == calibrate("rbc"))
    card = dict(snapshot.card, method="CE6 posterior quadrature", level=2 if official else 3,
                window=window, sources=_sources("rbc"),
                available_at=issued.isoformat(), cutoff=instant(as_of).isoformat(),
                clock="provider availability", sample_start=str(train.index[0]), through=str(last.name),
                observations=len(train), series=TARGET, provider=source,
                prefix_sha256=last.prefix_sha256, last_release=last.known.isoformat(),
                grid=asdict(RBC), versions=provenance()["versions"])
    diagnostics = dict(equilibrium=measurement._verify(snapshot.parameters, snapshot.solution),
                       identification=identification,
                       posteriors={prior: f.summary for prior, f in fits.items()},
                       covariance={prior: _covariance(f.mass) for prior, f in fits.items()},
                       weights={prior: f.mass.tolist() for prior, f in fits.items()})
    return _snapshot(card, snapshot.parameters, snapshot.solution, diagnostics)


def verify(snapshot):
    """Recheck the structural systems and posterior probability tables before reuse."""
    p, rows, card = snapshot.parameters, snapshot.solution, snapshot.card
    measurement._verify(p, rows)
    if card["method"] in ("benchmark", "custom calibration"):
        require("weights" not in snapshot.diagnostics, "Unexpected training weights")
        return
    first, last = _calendar(card.get("window"))
    if "window" in card and card["level"] == 2:
        require(card["window"] is None and card["provider"] == ["FRED"]
                and card["prefix_sha256"] == _CE14 and p == calibrate("rbc"), "Unexpected reference fit")
    require(card["method"] == "CE6 posterior quadrature" and card["grid"] == asdict(RBC)
            and instant(card["last_release"]) <= instant(card["cutoff"]) <= instant(card["available_at"])
            and str(first) == card["sample_start"] and card["observations"] >= 12
            and first + card["observations"] - 1 <= last
            and str(first + card["observations"] - 1) == card["through"],
            "Inconsistent training calendar")
    for prior in PRIORS:
        mass = array(snapshot.diagnostics["weights"][prior], (len(RBC.rhos), len(RBC.sds)))
        if "window" in card:
            cov = array(snapshot.diagnostics["covariance"][prior], (2, 2))
            require(np.max(abs(cov-_covariance(mass))) < 1e-12, "Invalid posterior covariance")
        summary = snapshot.diagnostics["posteriors"][prior]
        require(mass.min() >= 0 and abs(mass.sum()-1) < 1e-10
                and abs(np.sum(mass*RBC.rhos[:, None])-summary["rho"]) < 1e-10
                and abs(np.sum(mass*RBC.sds)-summary["sd"]) < 1e-10, "Invalid posterior mass")


def forecast(snapshot: Snapshot, rows, *, as_of, prior="flat"):
    """Apply frozen weights to a forward filter and predict one first release under P."""
    snapshot.check(as_of=as_of, name="rbc")
    require("weights" in snapshot.diagnostics and prior in PRIORS, "Expected a fitted prior")
    window = snapshot.card.get("window")
    history = _history(rows, as_of, window)
    n = snapshot.card["observations"]
    require(len(history) >= n and history.iloc[n-1].prefix_sha256 == snapshot.card["prefix_sha256"],
            "First-release training prefix changed")
    last = history.iloc[-1]
    require(last.name < _calendar(window)[1], "No next target in the study window")
    # Rebuild the state from the prefix. This never updates the posterior over (rho, sigma).
    for state, mean, variance in _filter(_systems(snapshot), history.log_growth):
        pass
    mass = np.asarray(snapshot.diagnostics["weights"][prior])
    distribution = Posterior(snapshot.diagnostics["posteriors"][prior], mass, mean, variance)
    capital, technology, lag = np.sum(state*mass[..., None], axis=(0, 1))
    prediction = distribution.gdp_forecast()
    lower, upper = (100*np.expm1(distribution.quantile(q)/100) for q in (.05, .95))
    require(-100 < lower < upper and np.isfinite([lower, upper, prediction]).all(),
            "Invalid predictive distribution")
    return dict(model_sha256=snapshot.digest, prior=prior, through=str(last.name), target=str(last.name+1),
                as_of=instant(as_of).isoformat(), prefix_sha256=last.prefix_sha256, measure="P",
                unit=snapshot.card["unit"], mean=prediction, p05=lower, p95=upper,
                filtered=dict(capital=capital, technology=technology, lagged_output=lag))


def simulate(snapshot: Snapshot, *, periods, seed, as_of, prior="flat"):
    """Draw one stationary path from a posterior mixture, independent of the latest filtered state."""
    snapshot.check(as_of=as_of, name="rbc")
    require("weights" in snapshot.diagnostics and prior in PRIORS and type(periods) is int
            and periods > 0 and type(seed) is int and seed >= 0, "Invalid posterior simulation")
    rng = np.random.default_rng(seed)
    mass = np.asarray(snapshot.diagnostics["weights"][prior])
    i, j = np.unravel_index(rng.choice(mass.size, p=mass.ravel()), mass.shape)
    system = _systems(snapshot)[i]
    y = system.simulate(periods, RBC.sds[j], rng)
    return dict(rho=system.rho, sd=RBC.sds[j], unit=snapshot.card["unit"],
                growth=(100*np.expm1(y/100)).tolist())


def parameters(snapshot: Snapshot, *, as_of, prior="flat"):
    """Expose posterior means as dated Phase 34 inputs. Forecasting retains the entire distribution."""
    from ..integration import Observation, Quantity
    snapshot.check(as_of=as_of, name="rbc")
    require("posteriors" in snapshot.diagnostics and prior in PRIORS, "Expected a fitted prior")
    moments = snapshot.diagnostics["posteriors"][prior]
    card = snapshot.card
    return tuple(Observation("rbc", name, Quantity(unit, "quarter", "parameter", "economy", "real", "P"),
                             moments[name], card["last_release"], card["cutoff"], card["available_at"],
                             snapshot.digest, "estimated", f"posterior mean, {prior} prior")
                 for name, unit in (("rho", "AR(1) persistence"), ("sd", "log TFP standard deviation")))
