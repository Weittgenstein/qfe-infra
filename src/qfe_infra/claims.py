"""Portable research facts. Keep a recomputable record separate from interpretation."""
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ._version import __version__
from .datasets.models import instant
from .experiments.archive import canonical, checksum, digest
from .integration import Information
from .numeric import finite_real as _real


def _text(label):
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Expected a nonempty description")
    return label


def _labels(labels):
    if isinstance(labels, str):
        raise ValueError("Expected a sequence of names")
    result = [_text(name) for name in labels]
    if len(result) != len(set(result)):
        raise ValueError("Repeated label")
    return result


def target_check(actual, *, target, tolerance, unit, horizon):
    """Compare a realized response with the requested target in the same units."""
    actual = _real(actual, "realization")
    target = _real(target, "target")
    tol = _real(tolerance, "tolerance")
    if tol < 0:
        raise ValueError("Negative tolerance")
    error = _real(abs(actual - target), "absolute error")
    return dict(actual=actual, target=target, error=error, tolerance=tol, met=error <= tol,
                unit=_text(unit), horizon=_text(horizon))


def research_record(inputs: Information, *, question, entrypoint, specification, facts,
                    assumptions=(), pending=()):
    """Bind structured results to the exact observations consumed by a calculation.

    Supply the selected observations, including any assumed or estimated inputs.
    A digest commits to the values without copying the underlying dataset. Keep
    the study code, data and runtime lockfile separately for reproduction.
    """
    if not isinstance(inputs, Information) or not inputs.versions:
        raise ValueError("Supply dated research inputs")
    pending = _labels(pending)
    if (not isinstance(specification, dict) or not specification or
            not isinstance(facts, dict) or (not pending and not facts)):
        raise ValueError("Supply a specification and results or pending steps")
    rows = inputs.versions
    provenance = Counter((x.name, x.role, x.method) for x in rows)
    sources = dict(as_of=inputs.as_of.isoformat(), digest=inputs.digest,
                   observations=len(rows), sources=sorted({x.source for x in rows}),
                   provenance=[dict(name=name, role=role, method=method, rows=n)
                               for (name, role, method), n in sorted(provenance.items())],
                   first_period=min(x.period_end for x in rows).isoformat(),
                   last_period=max(x.period_end for x in rows).isoformat(),
                   known_through=max(x.known_at for x in rows).isoformat(),
                   quantities={x.name: asdict(x.spec) for x in rows})
    record = dict(schema="research-facts.v1", qfe_infra=__version__, question=_text(question),
                  numpy=np.__version__, pandas=pd.__version__,
                  entrypoint=_text(entrypoint), inputs=sources, specification=specification,
                  facts=facts, assumptions=_labels(assumptions), pending=pending,
                  status="partial" if pending else "computed",
                  scope="Conditional calculation only. Identification and decisions require review.")
    # Detach mutable study objects and reject nonfinite numbers before reporting.
    return json.loads(canonical(record))


def iv_record(inputs: Information, *, question, outcome, endogenous, instruments, controls=(),
              effects=(), clusters=(), start=None, end=None, assumptions=(), pending=()):
    """Fit 2SLS on latest available entity-period cells within inclusive period bounds.

    Use explicit dummy columns for fixed effects and retain the realized design.
    Each clustering axis can be 'entity' or 'period'. Use the econometrics API
    directly for other groupings, weights or more general panel specifications.
    """
    from .econometrics import iv_2sls

    endogenous, instruments, controls = map(_labels, (endogenous, instruments, controls))
    names = _labels([outcome, *endogenous, *instruments, *controls])
    effects, clusters = _labels(effects), _labels(clusters)
    if (set(effects) | set(clusters)) - {"entity", "period"}:
        raise ValueError("Choose entity and/or period axes")
    start = None if start is None else instant(start)
    end = None if end is None else instant(end)
    # Information sorts by observation key then release date. A withdrawal
    # replaces the earlier value and must not silently change the cohort.
    latest = {}
    for row in inputs.versions:
        if (row.name in names and (start is None or row.period_end >= start)
                and (end is None or row.period_end <= end)):
            latest[row.key] = row
    if not latest:
        raise ValueError("Empty estimation window")
    cells = {}
    for row in latest.values():
        cells.setdefault((row.entity, row.period_end), {})[row.name] = row.read(row.spec)
    panel = pd.DataFrame.from_dict(cells, orient="index").sort_index()
    panel.index.names = ["entity", "period"]
    if set(panel.columns) != set(names) or panel.isna().any().any():
        raise ValueError("Missing input in a selected entity-period cell")

    axes = panel.index.to_frame()
    x = panel[controls]
    for axis in effects:
        dummies = pd.get_dummies(axes[axis].astype(str), prefix=axis, drop_first=True, dtype=float)
        if dummies.empty:
            raise ValueError("Need multiple groups per fixed effect")
        x = pd.concat([x, dummies], axis=1)
    fit = iv_2sls(panel[outcome], panel[endogenous], panel[instruments], controls=x,
                  cov="cluster" if clusters else "HC1", clusters=axes[clusters] if clusters else None)
    reg = fit.regression
    sample = [[entity, period.isoformat()] for entity, period in panel.index]
    specification = dict(outcome=outcome, endogenous=endogenous, instruments=instruments,
                         controls=controls, effects=effects, clusters=clusters,
                         design=list(reg.params.index), debiased=True,
                         start=start.isoformat() if start is not None else None,
                         end=end.isoformat() if end is not None else None,
                         linearmodels=version("linearmodels"))
    facts = dict(rows=sample, coefficients=reg.params.to_dict(), covariance=reg.covariance.to_dict(),
                 diagnostics=reg.diagnostics, first_stage=fit.first_stage.to_dict(orient="index"))
    return research_record(Information(inputs.as_of, tuple(latest.values())), question=question,
                           entrypoint="qfe_infra.claims.iv_record", specification=specification,
                           facts=facts, assumptions=assumptions, pending=pending)


def save_record(path, record):
    """Publish a new local JSON record only after writing it in full. Return its digest."""
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / "facts.json"
        temporary.write_text(canonical(record), encoding="utf-8")
        pin = checksum(temporary)
        path.hardlink_to(temporary)
    return pin


def verify_report(report, recomputed, *, pin=None):
    """Check all structured fields against a trusted rerun, without assessing prose."""
    if (not isinstance(recomputed, dict) or recomputed.get("schema") != "research-facts.v1"
            or not isinstance(report, dict)):
        raise ValueError("Expected a report and a fresh research record")
    if pin is not None and digest(report) != pin:
        raise ValueError("Report differs from the saved digest")
    changed = [k for k in sorted(set(report) | set(recomputed))
               if k not in report or k not in recomputed or canonical(report[k]) != canonical(recomputed[k])]
    if changed:
        raise ValueError("Mismatched report fields: " + ", ".join(changed))
