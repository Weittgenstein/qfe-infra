"""Issuer-specific prequential operating cash flow forecasts, in quarterly USD."""
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import groupby
from math import ceil

import numpy as np

from ..datasets.models import instant
from ..fundamentals.statements import fingerprint
from .accounting import _visible_filings
from .projection import Drivers, project


@dataclass(frozen=True)
class Plan:
    """Assumptions supplied at an origin, in order from the next quarter onward."""

    known_at: str
    drivers: tuple[Drivers, ...]

    def __post_init__(self):
        object.__setattr__(self, "known_at", instant(self.known_at).isoformat())
        if (not isinstance(self.drivers, tuple) or len(self.drivers) != 4
                or not all(isinstance(d, Drivers) for d in self.drivers)):
            raise ValueError("Expected four linked quarterly assumptions")


def _features(window, horizon):
    if any(r is None or r.revenue is None or r.revenue <= 0 or r.operating_cash_flow is None
           for r in window):
        return None
    base = window[horizon]
    scale = base.revenue
    seasonal = base.operating_cash_flow
    margin = sum(r.operating_cash_flow for r in window[1:]) / sum(r.revenue for r in window[1:])
    growth = window[-1].revenue / window[0].revenue
    return scale, [1., seasonal / scale, margin, growth], dict(seasonal=seasonal, ratio=scale * growth * margin)


def _fit(training, x, scale):
    import statsmodels.api as sm
    from sklearn.tree import DecisionTreeRegressor

    design = np.array([t["x"] for t in training])
    y = np.array([t["actual"] / t["scale"] for t in training])
    fit = sm.OLS(y, design).fit()
    # Both fits use the minimum-norm convention on a singular design.
    estimate = float(fit.predict([x])[0])
    manual = np.linalg.lstsq(design, y, rcond=1e-15)[0]
    if not np.isclose(estimate, x @ manual, rtol=1e-8, atol=1e-10):
        raise ValueError("OLS cross-check failed")
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=2, random_state=42).fit(design, y)
    return dict(ols=scale * estimate, tree=float(scale * tree.predict([x])[0])), int(fit.model.rank)


def _intervals(training, predictions, scale):
    bands = {}
    for key, point in predictions.items():
        errors = sorted(abs(r["points"][key] - r["actual"]) / r["scale"]
                        for r in training if key in r["points"])
        rank = ceil(.8 * (len(errors) + 1))
        if rank <= len(errors):
            half = errors[rank-1] * scale
            bands[key] = [point - half, point + half]
    return bands


def _replay(rows, horizon, plans):
    """Advance the public information set atomically at each disclosure timestamp."""
    known, first, pending = {}, {}, {}
    training, issued, exclusions = [], [], []
    for stamp, batch in groupby(rows, key=lambda r: r.known_at):
        origins = []
        for row in batch:
            q = row.ordinal
            if q not in first:
                first[q] = row
                origins.append(q)
                if q in pending and row.operating_cash_flow is not None:
                    training.append(dict(pending.pop(q), actual=row.operating_cash_flow,
                                         label_filing=row.filing_id, matured=stamp.isoformat()))
            if q not in known or known[q].published_at < row.published_at:
                known[q] = row
        for q in origins:
            current = known[q]
            key = dict(symbol=current.symbol, origin=q, target=q+horizon, horizon=horizon,
                       as_of=stamp.isoformat(), filing=current.filing_id)
            window = [known.get(i) for i in range(q-4, q+1)]
            features = _features(window, horizon)
            if q != max(known):
                exclusions.append(dict(key, reason="stale_origin"))
                continue
            if features is None:
                exclusions.append(dict(key, reason="missing_history_or_scale"))
                continue
            scale, x, points = features
            plan = plans.get((current.symbol, q))
            if plan is not None and instant(plan.known_at) <= stamp:
                path = project(current, plan.drivers[:horizon])
                points["linked"] = path[-1].operating_cash_flow
                key.update(plan=asdict(plan), projection=[p.record() for p in path])
            rank = None
            if len(training) >= 6:
                fitted, rank = _fit(training, x, scale)
                points.update(fitted)
            if not np.isfinite(list(points.values())).all():
                raise ValueError("Nonfinite forecast")
            entry = dict(key, scale=scale, x=x, points=points, history_sha256=fingerprint(window),
                         history=[s.filing_id for s in window], rank=rank,
                         training=[[r["target"], r["label_filing"], r["matured"]] for r in training],
                         intervals=_intervals(training, points, scale))
            pending[q+horizon] = entry
            issued.append(entry)
    return issued, exclusions, first, known


def _scores(matched, methods, field):
    scores = {}
    for method in methods:
        errors = [r["points"][method] - y[field] for r, y in matched]
        covered = [lo <= y[field] <= hi for r, y in matched if method in r["intervals"]
                   for lo, hi in [r["intervals"][method]]]
        scores[method] = dict(n=len(errors), mean_error=float(np.mean(errors)) if errors else None,
                              mae=float(np.mean(np.abs(errors))) if errors else None,
                              intervals=len(covered), coverage=float(np.mean(covered)) if covered else None)
    return scores


def study(rows, as_of, *, plans=None):
    """Score first observable releases. Supplying plans requires linked forecasts in matched scores."""
    cutoff = instant(as_of)
    rows = _visible_filings(rows, cutoff)
    methods = ["seasonal", "ratio", "ols", "tree"]
    if plans is not None:
        methods.append("linked")
    forecasts, targets, excluded, scores = [], [], [], []
    for symbol, group in groupby(rows, key=lambda r: r.symbol):
        statements = list(group)
        for horizon in (1, 4):
            issued, skipped, first, latest = _replay(statements, horizon, plans or {})
            forecasts.extend(issued)
            excluded.extend(skipped)
            matched, revised = [], []
            counts = Counter(r["reason"] for r in skipped)
            for entry in issued:
                q = entry["target"]
                original, last = first.get(q), latest.get(q)
                y = dict(symbol=symbol, target=q, horizon=horizon,
                         first_id=original and original.filing_id, first=original and original.operating_cash_flow,
                         known_at=original and original.known_at.isoformat(),
                         latest_id=last and last.filing_id, latest=last and last.operating_cash_flow)
                targets.append(y)
                if original is None:
                    reason = "missing_release" if q < max(first) else "open"
                elif y["first"] is None:
                    reason = "missing_first_cash_flow"
                elif "ols" not in entry["points"]:
                    reason = "training_warmup"
                elif not set(methods) <= entry["points"].keys():
                    reason = "missing_plan"
                else:
                    matched.append((entry, y))
                    if y["latest"] is not None and y["latest"] != y["first"]:
                        revised.append((entry, y))
                    continue
                counts[reason] += 1
                excluded.append(dict(symbol=symbol, horizon=horizon, origin=q-horizon, target=q, reason=reason))
            scores.append(dict(symbol=symbol, horizon=horizon, origins=len(first), issued=len(issued),
                               excluded=dict(counts), first=_scores(matched, methods, "first"),
                               changed_first=_scores(revised, methods, "first"),
                               changed_latest=_scores(revised, methods, "latest")))
    return dict(as_of=cutoff.isoformat(), unit="USD", input_sha256=fingerprint(rows),
                versions={n: version(n) for n in ("numpy", "statsmodels", "scikit-learn")},
                forecasts=forecasts, targets=targets, exclusions=excluded, scores=scores)
