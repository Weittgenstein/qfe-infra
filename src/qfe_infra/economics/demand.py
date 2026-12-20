"""Intensive-margin asset demand on dated holdings, with an excluded supply shifter."""
from dataclasses import asdict, dataclass
from datetime import date
from math import isfinite

import numpy as np
import pandas as pd

from ..datasets.models import session_date
from ..econometrics import Regression, iv_2sls, ols
from ..econometrics.causal import InstrumentalVariables
from ..fundamentals.statements import _instant


@dataclass(frozen=True)
class Holding:
    investor: str
    asset: str
    period: date
    quantity: float
    price: float
    supply_shift: float
    published_at: pd.Timestamp
    available_at: pd.Timestamp
    source: str
    revision: str

    def __post_init__(self):
        session_date(self.period)
        if not all(isinstance(s, str) and s.strip() for s in
                   (self.investor, self.asset, self.source, self.revision)):
            raise ValueError("Missing holding identity or source")
        for field in ("published_at", "available_at"):
            object.__setattr__(self, field, _instant(getattr(self, field)))
        if self.published_at.date() < self.period:
            raise ValueError("Publication precedes holdings")
        if (any(isinstance(v, bool) or not isfinite(v)
                for v in (self.quantity, self.price, self.supply_shift))
                or min(self.price, self.quantity) <= 0):
            raise ValueError("Need positive price and quantity and a finite shifter")


@dataclass
class DemandStudy:
    sample: pd.DataFrame
    descriptive: Regression
    iv: InstrumentalVariables
    identification: str


def estimate_demand(holdings, *, as_of, identification):
    """Log shares on log price with investor-asset and date effects. Small panels only."""
    if not isinstance(identification, str) or not identification.strip():
        raise ValueError("Document the supply shifter and its exclusion restriction")
    cutoff = _instant(as_of)
    visible = [asdict(r) for r in holdings if max(r.published_at, r.available_at) <= cutoff]
    if not visible:
        raise ValueError("No visible holdings")
    frame = pd.DataFrame(visible)
    keys = ["period", "asset", "investor"]
    if any(frame.duplicated(keys + [col]).any() for col in ("published_at", "revision")):
        raise ValueError("Ambiguous holding revision")
    sample = frame.sort_values(keys + ["published_at"]).drop_duplicates(keys, keep="last")
    sample = sample.set_index(keys)
    common = sample.groupby(level=["period", "asset"])[["price", "supply_shift"]].nunique()
    if (common > 1).any().any():
        raise ValueError("Inconsistent price or shifter for the same asset and date")

    # Explicit effects preserve the IV degrees of freedom and first-stage diagnostics.
    groups = sample.index.to_frame(index=False)
    pairs = pd.factorize(sample.index.droplevel("period"))[0]
    effects = pd.DataFrame(dict(pair=pairs, date=groups.period))
    controls = pd.get_dummies(effects, columns=["pair", "date"], drop_first=True, dtype=float)
    controls.index = sample.index
    clusters = sample.index.to_frame()[["asset", "period"]]
    y = np.log(sample.quantity)
    x = np.log(sample.price).to_frame("log_price")
    descriptive = ols(y, pd.concat([controls, x], axis=1), cov="cluster", clusters=clusters)
    iv = iv_2sls(y, x, sample[["supply_shift"]], controls=controls, cov="cluster", clusters=clusters)
    return DemandStudy(sample, descriptive, iv, identification)
