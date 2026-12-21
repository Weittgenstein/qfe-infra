"""CE6. Expanding RBC posterior forecasts against a frozen first-release GDP autoregression."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..datasets.macro import vintage
from ..econometrics import autoregression, block_mean_interval
from ..datasets.models import instant
from .estimation import PRIORS, RBC, fit_prefixes, provenance
from .julia_bridge import _encode
from .measurement import rbc_systems
from .nowcast import _lock_targets, _timeline
from .structural import require
from .study import END, SPEC, TARGET, UNITS


FIRST = pd.Period(SPEC["first_quarter"], freq="Q")
LAST = pd.Period(SPEC["last_quarter"], freq="Q")
TRAIN = 12


def _releases(rows, cutoff, *, first=FIRST, last=LAST):
    """Lock the same first numeric vintages as Phase 14. Disallow backfills and skipped origins."""
    start, end = first.start_time.date(), last.end_time.date()
    visible = [r for r in rows if r.known <= cutoff and start <= r.period <= end]
    require(all(r.unit == UNITS[TARGET] for r in visible), "Expected GDP growth in percent q/q SAAR")
    labels = {}
    for stamp in _timeline(visible, (), TARGET, cutoff):
        _lock_targets(labels, vintage(visible, stamp), TARGET, first, last)
    calendar = pd.period_range(first, periods=len(labels), freq="Q")
    require(len(labels) >= TRAIN and set(labels) == set(calendar), "Need continuous initial GDP releases")
    records, keys = [], []
    for q in calendar:
        row = labels[q]
        require(row.value > -100, "Annual growth must exceed -100 percent")
        require(not records or row.known > records[-1]["known"], "Out-of-order or simultaneous first releases")
        # A transport hash can cover future revisions. Hash the economic prefix separately.
        keys.append([str(q), float(row.value), row.revision, row.available.isoformat(),
                     row.release.isoformat() if row.release is not None else None])
        records.append(dict(quarter=q, value=row.value, log_growth=100*np.log1p(row.value/100),
                            known=row.known, release=row.release, available=row.available,
                            ingested=row.ingested, source=row.source, revision=row.revision,
                            prefix_sha256=sha256(_encode(keys)).hexdigest()))
    return pd.DataFrame(records).set_index("quarter")


def _forecast(releases, systems):
    initial = releases.value.iloc[:TRAIN]
    ar = autoregression(initial)
    intercept, slope = ar.coefficients.loc[["const", "L1.value"], "value"]
    baseline = dict(rule="AR(1) with intercept, fixed after initial releases", train=TRAIN,
                    through=str(ar.cutoff), frozen_at=releases.known.iloc[TRAIN-1].isoformat(),
                    intercept=intercept, slope=slope, stable=bool(ar.stable))
    # The final observation in a complete archive is strictly for scoring.
    stops = range(TRAIN, len(releases) + int(releases.index[-1] < LAST))
    fits = fit_prefixes(RBC, systems, releases.log_growth.to_numpy(), stops)
    forecasts, posteriors = [], []
    for n, estimates in zip(stops, fits, strict=True):
        last = releases.iloc[n-1]
        origin = dict(as_of=last.known, quarter=last.name+1, n_train=n, through=last.name,
                      prefix_sha256=last.prefix_sha256)
        point = dict(**origin, baseline=intercept+slope*last.value,
                     expanding_mean=releases.value.iloc[:n].mean())
        for prior, fit in estimates.items():
            lower, upper = (100*np.expm1(fit.quantile(q)/100) for q in (.05, .95))
            forecast = fit.gdp_forecast()
            require(np.isfinite([lower, upper, forecast]).all() and -100 < lower < upper
                    and forecast > -100, "Invalid predictive distribution")
            posteriors.append(dict(**origin, **fit.summary, forecast=forecast, p05=lower, p95=upper))
            if prior == "flat":
                point.update(forecast=forecast, p05=lower, p95=upper)
            else:
                point["regularized"] = forecast
        forecasts.append(point)
    return baseline, pd.DataFrame(forecasts).set_index("quarter"), pd.DataFrame(posteriors).set_index(
        ["quarter", "prior"])


def _score(forecasts, releases):
    outcomes = releases[["known", "value", "revision", "source"]].rename(columns={"value": "actual"})
    scores = forecasts.join(outcomes, how="inner", validate="one_to_one")
    require((scores.known > scores.as_of).all(), "GDP target already available at origin")
    scores["covered"] = scores.actual.between(scores.p05, scores.p95)
    metrics = dict(n=len(scores), unscored=len(forecasts)-len(scores))
    if len(scores):
        for model in ("forecast", "regularized", "baseline", "expanding_mean"):
            error = scores[model] - scores.actual
            scores[model+"_error"] = error
            metrics[model] = dict(mae=error.abs().mean(), rmse=np.sqrt(error.pow(2).mean()))
        gap = scores.forecast_error.abs()-scores.baseline_error.abs()
        metrics["coverage_90"] = scores.covered.mean()
        metrics["mae_gap"] = block_mean_interval(gap, block=4, seed=606) if len(scores) > 4 else None
    return scores, metrics


def vintage_study(rows, source, *, as_of=END, **runtime):
    """Use a complete GDP archive. Keep the last prediction when its outcome is still unavailable."""
    cutoff = instant(as_of)
    require(cutoff <= instant(END), "Cutoff beyond the study window")
    releases = _releases(rows, cutoff)
    report, systems = rbc_systems(RBC.rhos, **runtime)
    start = perf_counter()
    baseline, forecasts, posteriors = _forecast(releases, systems)
    scores, metrics = _score(forecasts, releases)
    summary = dict(source=source, **provenance(), measure="P", target=TARGET, unit=UNITS[TARGET],
                   target_vintage="first visible numeric release", clock="provider availability",
                   first_quarter=str(FIRST), last_quarter=str(LAST), frequency="quarterly", horizon=1,
                   as_of=cutoff.isoformat(), grid=asdict(RBC), priors=PRIORS, primary="flat",
                   rbc=report, baseline=baseline, metrics=metrics, python_study_seconds=perf_counter()-start)
    for name in ("structural_study.py", "study.py", "nowcast.py"):
        summary["sources"][name] = sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    return summary, dict(releases=releases, forecasts=forecasts, posteriors=posteriors, scores=scores)
