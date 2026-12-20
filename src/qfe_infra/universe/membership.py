"""Point-in-time membership and suspension state at each daily close."""

from dataclasses import dataclass

import pandas as pd

from ..config import utc_timestamp


def session_label(value):
    stamp = utc_timestamp(value)
    if stamp != stamp.normalize():
        raise ValueError("Expected a UTC-midnight session label")
    return stamp


@dataclass(frozen=True)
class UniverseChange:
    """known_on is the first session whose close can use this information."""

    symbol: str
    effective: pd.Timestamp
    known_on: pd.Timestamp
    member: bool | None = None
    suspended: bool | None = None
    delisted: bool | None = None

    def __post_init__(self):
        object.__setattr__(self, "effective", session_label(self.effective))
        object.__setattr__(self, "known_on", session_label(self.known_on))
        if self.delisted is not None and self.delisted is not True:
            raise ValueError("Delisting is terminal; use delisted=True")
        if self.member is None and self.suspended is None and self.delisted is None:
            raise ValueError("A change requires member, suspended or delisted")
        for value in (self.member, self.suspended):
            if value is not None and type(value) is not bool:
                raise ValueError("Universe states must be booleans")


def universe_masks(observed, changes, *, at_open=False):
    """With no supplied history, eligibility begins at the first observed bar."""
    suspended = pd.DataFrame(False, index=observed.index, columns=observed.columns)
    delisted = suspended.copy()
    if changes is None:
        return observed.cummax(), suspended, delisted
    member = suspended.copy()
    seen = set()
    # Later effective dates take priority. Late reports of older states cannot
    # overwrite newer states which are already known.
    for change in sorted(changes, key=lambda c: c.effective):
        if change.symbol not in observed.columns:
            raise ValueError(f"Unknown universe symbol: {change.symbol}")
        # A close-time announcement cannot affect that same session's open.
        known = change.known_on + pd.Timedelta(days=int(at_open))
        first = max(change.effective, known)
        for name, mask in (("member", member), ("suspended", suspended), ("delisted", delisted)):
            state = getattr(change, name)
            if state is None:
                continue
            key = (change.symbol, change.effective, name)
            if key in seen:
                raise ValueError(f"Duplicate {name} change for {change.symbol}")
            seen.add(key)
            mask.loc[first:, change.symbol] = state
    return member & ~delisted, suspended, delisted
