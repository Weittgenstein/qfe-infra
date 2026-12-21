"""Phase 45. Replicate-weight uncertainty for multiply imputed household moments."""
from email.utils import parsedate_to_datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from ..datasets.models import instant
from .survey_exposure import household_balances


SUMMARY = "scfp2022excel.zip"
WEIGHTS = "scf2022rw1s.zip"
PINS = {SUMMARY: "5f73e38bc9260cb0a4aa132fb62db460644c357a4f2a4ea3a6ba81e89c0115f4",
        WEIGHTS: "0135b0bcc2858bd326010ef16c1ca6c7c10f55e53c93e4f3b92fd408b342f239"}


def _archive(root, name, cutoff):
    meta = json.loads((Path(root)/(name+".json")).read_bytes())
    if (meta["url"] != "https://www.federalreserve.gov/econres/files/"+name
            or not instant(parsedate_to_datetime(meta["last_modified"])) <= instant(meta["ingested_at"]) <= cutoff):
        raise ValueError("Invalid source or unavailable survey edition")
    data = (Path(root)/name).read_bytes()
    if not (len(data) == meta["bytes"] and sha256(data).hexdigest() == meta["sha256"] == PINS[name]):
        raise ValueError("Survey archive version mismatch")
    return ZipFile(BytesIO(data)), {k: meta[k] for k in ("url", "ingested_at", "sha256", "last_modified")}


def combine(implicates, replicates):
    """Sampling variance of first-implicate replicates plus adjusted between-imputation variance."""
    x, r = (np.asarray(a, dtype=float) for a in (implicates, replicates))
    if (x.ndim != 2 or r.ndim != 2 or x.shape[1] != r.shape[1] or not x.shape[1]
            or min(len(x), len(r)) < 2 or not np.isfinite(x).all() or not np.isfinite(r).all()):
        raise ValueError("Expected complete, aligned estimate matrices")
    between = (1 + 1/len(x))*np.atleast_2d(np.cov(x.T, ddof=1))
    sampling = np.atleast_2d(np.cov(r.T, ddof=1))
    return x.mean(0), sampling, between


def _statistics(frame, weights):
    """Compute a column of survey statistics for every weight vector."""
    if (weights.ndim != 2 or weights.shape[0] != len(frame) or np.min(weights) < 0
            or not np.isfinite(weights).all() or not np.isfinite(frame.to_numpy()).all()):
        raise ValueError("Invalid survey data or weights")

    def normalized(mask):
        w = weights[mask]
        size = w.sum(axis=0)
        if np.min(size) <= 0:
            raise ValueError("Empty weighted domain")
        return w/size

    w = normalized(slice(None))
    report = {key: frame[name].to_numpy() @ w for key, name in (
        ("income", "NORMINC"), ("assets", "ASSET"), ("debt", "DEBT"), ("networth", "NETWORTH"),
        ("liquid", "LIQ"), ("retirement", "RETQLIQ"), ("indebted_share", "HDEBT"))}
    age, income = frame.AGE.to_numpy(), frame.NORMINC.to_numpy()
    for key, mask in (("working_income", (age >= 25) & (age <= 64)), ("retired_income", age >= 65)):
        report[key] = income[mask] @ normalized(mask)
    labor = (age >= 25) & (age <= 54) & (income > 0)
    logy = np.log(income[labor])
    q = normalized(labor)
    report["income_log_sd"] = np.sqrt(np.maximum(0., logy**2 @ q - (logy @ q)**2))
    for key, values in (("networth", frame.NETWORTH.to_numpy()), ("liquid", frame.LIQ.to_numpy())):
        order = np.argsort(values, kind="stable")
        cumulative = np.cumsum(weights[order], axis=0)
        for label, rank in (("p10", .1), ("median", .5), ("p90", .9)):
            report[label+"_"+key] = values[order[(cumulative >= rank*cumulative[-1]).argmax(axis=0)]]
    return pd.DataFrame(report)


def survey_statistics(frame, weights):
    """SCF domains. Replicate weights must already include resampling multiplicities, keyed by YY1."""
    if (not weights.index.is_unique or weights.columns.has_duplicates
            or not (frame.Y1//10 == frame.YY1).all() or not (frame.Y1 % 10).isin(range(1, 6)).all()
            or not frame.Y1.is_unique or not frame.groupby("YY1").size().eq(5).all()
            or (frame.WGT <= 0).any() or set(frame.YY1) != set(weights.index)):
        raise ValueError("Incomplete implicates or household keys")
    groups = [frame.loc[frame.Y1 % 10 == i].sort_values("YY1") for i in range(1, 6)]
    points = pd.concat([_statistics(f, f[["WGT"]].to_numpy()) for f in groups], ignore_index=True)
    first = groups[0]
    draws = _statistics(first, weights.loc[first.YY1].to_numpy(dtype=float))
    mean, sampling, imputation = combine(points, draws)
    total = sampling+imputation
    return dict(moments=dict(zip(points.columns, mean.tolist())), households=len(first),
                uncertainty=dict(order=points.columns.tolist(), replicates=len(draws),
                                 sampling=sampling.tolist(), imputation=imputation.tolist(),
                                 covariance=total.tolist(),
                                 se=dict(zip(points.columns, np.sqrt(total.diagonal()).tolist()))))


def scf_moments(root, *, as_of):
    """Load both pinned SCF editions offline. Do not pool the five implicates."""
    cutoff = instant(as_of)
    data, summary = _archive(root, SUMMARY, cutoff)
    with data:
        frame, error = household_balances(data, extra=["AGE", "NORMINC", "LIQ", "RETQLIQ"])
    archive, info = _archive(root, WEIGHTS, cutoff)
    with archive, archive.open("p22_rw1.dta") as f:
        raw = pd.read_stata(f)
    if len(raw) != 4595 or not (raw.y1 == raw.yy1.astype("int64")*10+1).all():
        raise ValueError("Invalid first implicate")
    def columns(prefix):
        return raw[[prefix+str(i) for i in range(1, 1000)]].to_numpy(dtype=float)
    w, m = columns("wt1b"), columns("mm")
    missing = np.isnan(w)
    if (not np.array_equal(missing, np.isnan(m)) or not np.all(m[~missing] >= 1)
            or not np.all(w[~missing] > 0) or not np.all(m[~missing] % 1 == 0)):
        raise ValueError("Unmatched replicate weights and multiplicities")
    weights = pd.DataFrame(np.where(missing, 0., w*m), index=raw.yy1)
    result = survey_statistics(frame, weights)
    return dict(result, year=2022, unit="2025 USD, fractions and log standard deviation",
                sources=[summary, info], available_at=max(instant(i["ingested_at"]) for i in
                                                           (summary, info)).isoformat(),
                diagnostics=dict(max_balance_error=error, assets_less_debt=(
                    result["moments"]["assets"]-result["moments"]["debt"]-result["moments"]["networth"])))
