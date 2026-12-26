"""Economic quantities and immutable, cutoff-specific inputs for research programs."""
from dataclasses import dataclass
from hashlib import sha256
from functools import cached_property
import json

import pandas as pd

from .datasets.models import instant
from .numeric import finite_real as _real


def _label(value):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError("Expected a nonempty label without surrounding whitespace")
    return value


@dataclass(frozen=True)
class Quantity:
    """A model port. State the price base (including currency), population and clock."""

    unit: str
    frequency: str
    kind: str
    population: str
    basis: str
    measure: str = "observed"

    def __post_init__(self):
        for value in vars(self).values():
            _label(value)
        if self.kind not in ("stock", "flow", "rate", "index", "parameter", "price"):
            raise ValueError("Unknown quantity kind")
        if self.measure not in ("observed", "P", "Q", "scenario"):
            raise ValueError("Unknown measure")


@dataclass(frozen=True)
class Observation:
    """One numeric fact or explicit withdrawal (None). A latent input is a filtered estimate."""

    entity: str
    name: str
    spec: Quantity
    value: float | None
    period_end: pd.Timestamp
    published_at: pd.Timestamp
    available_at: pd.Timestamp
    source: str
    role: str = "observable"
    method: str = ""

    def __post_init__(self):
        for name in ("entity", "name", "source"):
            _label(getattr(self, name))
        for name in ("period_end", "published_at", "available_at"):
            object.__setattr__(self, name, instant(getattr(self, name)))
        if self.period_end > self.published_at or not isinstance(self.spec, Quantity):
            raise ValueError("Invalid observation period or specification")
        if self.role not in ("observable", "estimated", "filtered", "assumed"):
            raise ValueError("Private states and future labels are inadmissible")
        if self.role != "observable" or self.method:
            _label(self.method)
        if self.value is not None:
            object.__setattr__(self, "value", _real(self.value, self.name))

    @property
    def known_at(self):
        return max(self.published_at, self.available_at)

    @property
    def key(self):
        return self.entity, self.name, self.period_end

    def read(self, expected):
        if self.spec != expected:
            raise ValueError(f"Incompatible economic quantity for {self.name}")
        if self.value is None:
            raise ValueError(f"Unavailable value for {self.name}")
        return self.value

    @cached_property
    def digest(self):
        data = dict(vars(self), spec=vars(self.spec))
        return sha256(json.dumps(data, default=str, sort_keys=True, allow_nan=False).encode()).hexdigest()


def derive(inputs, *, entity, name, spec, value, method, completed_at, role="estimated"):
    """Name the conversion and bind its output to every dated input, including assumptions."""
    rows = tuple(inputs)
    stamp = instant(completed_at)
    if not rows or role == "observable" or stamp < max(x.known_at for x in rows):
        raise ValueError("Derived quantity needs eligible inputs and a computation timestamp")
    source = sha256("".join(x.digest for x in rows).encode()).hexdigest()
    return Observation(entity, name, spec, value, max(x.period_end for x in rows),
                       stamp, stamp, source, role, method)


@dataclass(frozen=True)
class Information:
    """Only public versions visible to this caller. Never retain a provider or its future rows."""

    as_of: pd.Timestamp
    versions: tuple[Observation, ...]

    def __post_init__(self):
        cutoff = instant(self.as_of)
        rows = sorted(self.versions, key=lambda x: (x.key, x.published_at))
        seen, specs = set(), {}
        for row in rows:
            if row.known_at > cutoff or (row.key, row.published_at) in seen:
                raise ValueError("Future or ambiguous release")
            seen.add((row.key, row.published_at))
            if specs.setdefault(row.name, row.spec) != row.spec:
                raise ValueError("Quantity changed without a new series or explicit conversion")
        object.__setattr__(self, "as_of", cutoff)
        object.__setattr__(self, "versions", tuple(rows))

    def history(self, entity, name, *, first=False):
        """One version per period. Never replace a missing first value with a revision."""
        results = {}
        for row in self.versions:
            if row.entity == entity and row.name == name:
                if not first or row.period_end not in results or row.known_at < results[row.period_end].known_at:
                    results[row.period_end] = row
        return tuple(results.values())

    @cached_property
    def digest(self):
        return sha256((self.as_of.isoformat() + "".join(r.digest for r in self.versions)).encode()).hexdigest()


def observe(provider, *, as_of):
    """Host-side adapter. Providers yield normalized releases in arbitrary order."""
    cutoff = instant(as_of)
    return Information(cutoff, tuple(x for x in provider if x.known_at <= cutoff))


@dataclass(frozen=True)
class ExecutionClock:
    decision_at: pd.Timestamp
    submitted_at: pd.Timestamp
    executed_at: pd.Timestamp
    received_at: pd.Timestamp
    settled_at: pd.Timestamp

    def __post_init__(self):
        for key in vars(self):
            object.__setattr__(self, key, instant(getattr(self, key)))
        if (not self.decision_at <= self.submitted_at <= self.executed_at <= self.received_at
                or self.settled_at < self.executed_at):
            raise ValueError("Inconsistent submission, fill or settlement chronology")
