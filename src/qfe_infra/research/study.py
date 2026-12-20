"""Compare horizons on shared signal dates and freeze redundancy decisions in training."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .labels import chronological_split, forward_returns
from .metrics import daily_metrics, stability, summarize


@dataclass
class Study:
    settings: dict
    split: pd.Series
    labels: pd.DataFrame
    daily: pd.DataFrame
    summary: pd.DataFrame
    correlations: pd.DataFrame
    overlap: pd.DataFrame
    selection: pd.DataFrame


def factor_correlations(values, *, minimum=5):
    """Equal-weight average of daily pairwise Spearman correlations and overlap days."""
    if type(minimum) is not int or minimum < 2:
        raise ValueError("minimum must be at least two")
    daily = values.groupby(level="datetime").corr(method="spearman", min_periods=minimum)
    by = daily.groupby(level=-1, sort=False)
    return by.mean().reindex(values.columns), by.count().reindex(values.columns)


def screen_redundancy(train, correlations, overlap, *, threshold=.8, min_days=20):
    """Greedy order by absolute training Rank IC, preserving an audit trail."""
    if not 0 < threshold <= 1 or type(min_days) is not int or min_days < 1:
        raise ValueError("Invalid redundancy threshold or minimum days")
    order = train.rank_ic.abs().sort_values(ascending=False, kind="stable").index
    kept, rows = [], []
    for name in order:
        ic = train.loc[name, "rank_ic"]
        days = train.loc[name, "rank_ic_days"]
        reason, reference = "keep", None
        if pd.isna(ic) or days < min_days:
            reason = "insufficient_history"
        else:
            for other in kept:
                corr = correlations.loc[name, other]
                if pd.isna(corr) or overlap.loc[name, other] < min_days:
                    reason, reference = "insufficient_overlap", other
                    break
                if abs(corr) >= threshold:
                    reason, reference = "redundant", other
                    break
        if reason == "keep":
            kept.append(name)
        rows.append(dict(factor=name, train_rank_ic=ic, days=days, decision=reason, reference=reference))
    return pd.DataFrame(rows).set_index("factor")


def run_study(panel, values, *, train_end, validation_end, horizons=(1, 5, 20),
              primary=5, groups=5, minimum=5, threshold=.8, min_days=20, embargo=0):
    """Evaluate a fixed point-in-time factor table. No fitting on validation or test dates."""
    horizons = tuple(horizons)
    if primary not in horizons:
        raise ValueError("The primary horizon must be evaluated")
    sessions = panel.sessions
    labels = forward_returns(panel, horizons)
    split = chronological_split(sessions, train_end=train_end, validation_end=validation_end,
                                horizon=max(horizons), embargo=embargo)
    if not values.index.is_unique or not values.index.isin(labels.index).all():
        raise ValueError("Factor rows must belong to the panel")
    eligible = panel.history("eligible", as_of=sessions[-1]).to_numpy().ravel()
    # Keep the full calendar so completely empty days interrupt turnover calculations.
    x = values.reindex(labels.index)
    x.loc[~eligible] = np.nan
    blocks = split.reindex(labels.index.get_level_values("datetime")).to_numpy()
    daily, summaries = {}, {}
    for block in ("train", "validation", "test"):
        subset = x.loc[blocks == block]
        stats = stability(subset, groups=groups, minimum=minimum)
        if block == "train":
            corr, overlap = factor_correlations(subset, minimum=minimum)
        for h in horizons:
            metrics = daily_metrics(subset, labels.loc[subset.index, h], groups=groups, minimum=minimum)
            daily[block, h] = metrics.join(stats)
            summaries[block, h] = summarize(daily[block, h])
        if block == "train":
            selection = screen_redundancy(summaries[block, primary], corr, overlap,
                                          threshold=threshold, min_days=min_days)
    settings = dict(train_end=str(train_end), validation_end=str(validation_end), embargo=embargo,
                    horizons=list(horizons), primary=primary, groups=groups, minimum=minimum,
                    threshold=threshold, min_days=min_days, factors=list(values.columns),
                    preprocessing=values.attrs.get("preprocessing"), cache_key=values.attrs.get("cache_key"))
    return Study(settings, split, labels, pd.concat(daily, names=["split", "horizon"]),
                 pd.concat(summaries, names=["split", "horizon"]), corr, overlap, selection)
