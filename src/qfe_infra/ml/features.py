"""Shared feature construction for supervised samples and unlabeled closes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..factors import preprocess
from ..universe.membership import session_label


@dataclass(frozen=True)
class FeatureSpec:
    """Ordered registered factors with optional within-session scaling."""

    names: tuple[str, ...]
    scale: str | None = None

    def __post_init__(self):
        if isinstance(self.names, str):
            raise ValueError("Pass a sequence of factor names")
        names = tuple(self.names)
        if (not names or any(not isinstance(n, str) or not n for n in names)
                or len(set(names)) != len(names)):
            raise ValueError("Expected distinct factor names")
        object.__setattr__(self, "names", names)
        if self.scale not in (None, "rank", "zscore"):
            raise ValueError("Unknown cross-sectional scale")

    def _grid(self, engine, day):
        mask = engine.panel.history("eligible", as_of=day)
        index = pd.MultiIndex.from_product([mask.index, mask.columns])
        eligible = pd.Series(mask.to_numpy().ravel(), index=index, name="eligible")
        raw = engine.compute(self.names, as_of=day, eligible_only=False)
        if (not raw.index.equals(index) or raw.index.names != index.names
                or tuple(raw.columns) != self.names):
            raise ValueError("Expected exact panel grid and ordered features")
        values = preprocess(raw, eligible=eligible, clip=None, scale=self.scale)
        if np.isinf(values.to_numpy()).any():
            raise ValueError("Infinite transformed features")
        return values, eligible

    def predict_input(self, engine, *, as_of):
        """Return complete eligible rows at one close, without computing labels."""
        day = session_label(as_of)
        if day not in engine.panel.sessions:
            raise ValueError("Prediction date must be a panel session")
        values, _ = self._grid(engine, day)
        return values.xs(day, level="datetime", drop_level=False).dropna()
