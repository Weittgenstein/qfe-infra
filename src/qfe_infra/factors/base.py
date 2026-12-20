"""Definitions for vectorized daily factors."""

from collections.abc import Callable
from dataclasses import dataclass
import re

import pandas as pd


@dataclass(frozen=True)
class Factor:
    """lookback counts required consecutive price bars, including today's."""

    name: str
    inputs: tuple[str, ...]
    lookback: int
    formula: Callable[[dict[str, pd.DataFrame]], pd.DataFrame]
    version: int = 1
    description: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", self.name):
            raise ValueError("Use an uppercase factor name with letters, digits and underscores")
        if (not isinstance(self.inputs, tuple) or not self.inputs
                or any(not isinstance(x, str) or not x for x in self.inputs)
                or len(set(self.inputs)) != len(self.inputs)):
            raise ValueError("inputs must be a nonempty tuple of distinct field names")
        for value in (self.version, self.lookback):
            if type(value) is not int or value <= 0:
                raise ValueError("version and lookback must be positive integers")
        if not callable(self.formula):
            raise TypeError("formula must be callable")

    def metadata(self):
        return dict(name=self.name, inputs=list(self.inputs), lookback=self.lookback,
                    version=self.version, description=self.description)
