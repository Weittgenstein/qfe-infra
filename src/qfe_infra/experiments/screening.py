"""Incremental cross-sectional information through a training close."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..ml import FeatureSpec
from ..research import factor_correlations, forward_returns, screen_redundancy
from ..universe.membership import session_label


@dataclass
class Screen:
    cutoff: pd.Timestamp
    decisions: pd.DataFrame
    daily: pd.DataFrame
    correlations: pd.DataFrame
    overlap: pd.DataFrame

    @property
    def kept(self):
        return tuple(self.decisions.index[self.decisions.decision.eq("keep")])


def _rank_information(x, target, control, minimum):
    """Partial Spearman IC. Rerank all three variables on each common sample."""
    sample = pd.concat([x, target, control], axis=1, ignore_index=True).dropna()
    by_date = sample.groupby(level="datetime")
    ranks = by_date.rank()
    ranks -= ranks.groupby(level="datetime").transform("mean")
    a, b, z = (ranks[i] for i in range(3))

    def dot(left, right):
        return (left * right).groupby(level="datetime").sum()

    def correlation(left, right):
        norm = np.sqrt(dot(left, left) * dot(right, right))
        return (dot(left, right) / norm.where(norm > 0)).clip(-1, 1)

    ab, az, bz = correlation(a, b), correlation(a, z), correlation(b, z)
    usable = by_date.size().ge(minimum)
    denom = np.sqrt((1 - az**2) * (1 - bz**2))
    partial = (ab - az * bz) / denom.where(denom > 0)
    return ab.where(usable), partial.clip(-1, 1).where(usable)


def screen(engine, candidates, *, baseline, cutoff, horizon, minimum=5, min_days=20,
           threshold=.8):
    """Restrict both features and labels to the same historical prefix."""
    if isinstance(candidates, str) or not candidates:
        raise ValueError("Supply one or more candidate names")
    names = tuple(candidates)
    if type(minimum) is not int or minimum < 3 or type(min_days) is not int or min_days < 1:
        raise ValueError("Partial ranks require at least three pairs and positive min_days")
    if not 0 < threshold <= 1:
        raise ValueError("Invalid redundancy threshold")
    cutoff = session_label(cutoff)
    panel = engine.panel
    if cutoff not in panel.sessions:
        raise ValueError("Expected a training session")
    y = forward_returns(panel, [horizon], as_of=cutoff)[horizon]
    dates = panel.sessions[panel.sessions <= cutoff][:-(horizon + 1)]
    if dates.empty:
        raise ValueError("No mature training sessions")
    features = FeatureSpec((baseline, *names))
    x, _ = features._grid(engine, dates[-1])
    y = y.loc[x.index]
    corr, overlap = factor_correlations(x, minimum=minimum)
    partial, summary = {}, {}
    for name in names:
        raw, incremental = _rank_information(x[name], y, x[baseline], minimum)
        partial[name] = incremental.reindex(dates)
        summary[name] = dict(raw_rank_ic=raw.mean(), rank_ic=incremental.mean(),
                             rank_ic_days=incremental.count(),
                             baseline_correlation=corr.loc[name, baseline],
                             baseline_overlap=overlap.loc[name, baseline])
    stats = pd.DataFrame.from_dict(summary, orient="index").rename_axis("factor")
    # Give the fixed baseline priority, then apply Phase 6 screening to the survivors.
    weak = stats.baseline_overlap.lt(min_days) | stats.baseline_correlation.isna()
    duplicate = stats.baseline_correlation.abs().ge(threshold)
    pool = stats.loc[~(weak | duplicate)]
    if len(pool):
        kept = screen_redundancy(pool, corr, overlap, threshold=threshold, min_days=min_days)
        order = [*kept.index, *stats.index[weak | duplicate]]
        decisions = stats.loc[order].join(kept[["decision", "reference"]])
    else:
        decisions = stats.assign(decision=None, reference=None)
    decisions.loc[stats.index[duplicate], "decision"] = "redundant"
    decisions.loc[stats.index[weak], "decision"] = "insufficient_overlap"
    decisions.loc[stats.index[weak | duplicate], "reference"] = baseline
    decisions = decisions.rename(columns={"rank_ic": "partial_rank_ic", "rank_ic_days": "days"})
    return Screen(cutoff, decisions, pd.DataFrame(partial, index=dates), corr, overlap)
