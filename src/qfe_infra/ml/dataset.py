"""Complete-case supervised samples on a shared, purged session calendar."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..research import chronological_split, forward_returns
from ..universe.membership import session_label

PARTITIONS = ("train", "validation", "test")


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.DataFrame
    split: pd.Series
    maturity: pd.DataFrame
    audit: pd.DataFrame

    @property
    def counts(self):
        """Count each panel row once in its original calendar block."""
        counts = self.audit.groupby(["block", "reason"]).size().unstack(fill_value=0)
        return counts.reindex(PARTITIONS, fill_value=0)

    def samples(self, partition, *, as_of=None, min_samples=1):
        """Return aligned copies with every requested target known by the cutoff close."""
        if partition not in PARTITIONS:
            raise ValueError("Unknown sample partition")
        if type(min_samples) is not int or min_samples < 1:
            raise ValueError("Expected a positive minimum sample count")
        dates = self.split.eq(partition)
        if as_of is not None:
            dates &= self.maturity[max(self.y.columns)].le(session_label(as_of))
        keep = self.X.index.get_level_values("datetime").isin(dates.index[dates])
        if keep.sum() < min_samples:
            raise ValueError(f"Insufficient {partition} samples: {keep.sum()} < {min_samples}")
        x = self.X.loc[keep].copy()
        return x, self.y.loc[x.index].copy()


def build_dataset(engine, spec, *, train_end, validation_end, horizons=(1,), embargo=0, as_of=None):
    """Freeze the calendar split, optionally computing only a historical prefix."""
    panel = engine.panel
    sessions = panel.sessions
    horizons = tuple(horizons)
    cutoff = sessions[-1] if as_of is None else session_label(as_of)
    if cutoff not in sessions:
        raise ValueError("Dataset cutoff must be a panel session")
    labels = forward_returns(panel, horizons, as_of=cutoff)
    split = chronological_split(sessions, train_end=train_end, validation_end=validation_end,
                                horizon=max(horizons), embargo=embargo)
    values, eligible = spec._grid(engine, cutoff)
    if (not labels.index.equals(values.index) or labels.index.names != values.index.names
            or tuple(labels.columns) != horizons):
        raise ValueError("Expected labels on the exact feature grid and requested horizons")
    if np.isinf(labels.to_numpy()).any():
        raise ValueError("Infinite forward returns")

    calendar = sessions.to_series()
    maturity = pd.DataFrame({h: calendar.shift(-1 - h) for h in horizons})
    block = pd.Series("test", index=sessions)
    block.loc[:session_label(validation_end)] = "validation"
    block.loc[:session_label(train_end)] = "train"
    # Separate embargo at block starts from boundary purge at block ends.
    early = block.groupby(block).cumcount().lt(embargo) & block.ne("train")
    days = values.index.get_level_values("datetime")
    audit = pd.DataFrame(index=values.index)
    audit["block"] = days.map(block)
    audit["split"] = days.map(split)
    immature = days.map(maturity[max(horizons)]) > cutoff
    audit["reason"] = np.select(
        [days.isin(sessions[early]), audit.split.eq("purged"), immature, ~eligible,
         values.isna().any(axis=1), labels.isna().any(axis=1)],
        ["embargo", "purged", "immature", "ineligible", "missing_feature", "missing_label"],
        default="kept",
    )
    keep = audit.reason.eq("kept")
    return Dataset(values.loc[keep], labels.loc[keep], split, maturity, audit)
