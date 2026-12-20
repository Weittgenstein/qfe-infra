"""Shared experiment declarations for local callers and constrained adapters."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from ..research.demo import demo
from ..universe import MarketPanel
from .factors import FactorTrial
from .registry import Registry
from .search import SearchSpace


def declare_family(registry: Registry, *, hypothesis, factors=None, horizons=(5,), scales=("zscore",),
                   clip="mad", snapshot=None, seed=None, train_end=None, validation_end=None,
                   embargo=0, groups=3, minimum=3, min_days=5, round_trip_bps=0.,
                   expression=(), budget=None, search_seed=13) -> str:
    """Expand the ordered grid and archive the train/validation prefix in one declaration."""
    if snapshot:
        if seed is not None:
            raise ValueError("Choose a snapshot or a synthetic seed")
        panel = MarketPanel.from_snapshot(snapshot)
    else:
        seed = 42 if seed is None else seed
        with TemporaryDirectory() as tmp:
            panel = demo(Path(tmp), seed=seed, periods=300, count=12)
    days = panel.sessions
    expressions = {}
    for item in expression:
        name, separator, source = item.partition("=")
        if not separator or name in expressions:
            raise ValueError("Expected distinct NAME=FORMULA declarations")
        expressions[name] = source
    search = None if budget is None else SearchSpace(budget, search_seed)
    if search and expressions:
        raise ValueError("Choose --budget or --expression")
    names = [*(factors or []), *(search.propose() if search else expressions)]
    names = names or ["MOM_20", "REV_5"]
    trials = [FactorTrial(name, h, None if scale == "none" else scale,
                          None if clip == "none" else clip)
              for name, h, scale in product(names, horizons, scales)]
    return registry.declare(
        panel, trials, hypothesis=hypothesis, data_seed=seed, expressions=expressions or None,
        search=search,
        source_kind="snapshot" if snapshot else "synthetic",
        train_end=train_end or days[int(.6 * len(days)) - 1],
        validation_end=validation_end or days[int(.8 * len(days)) - 1],
        embargo=embargo, groups=groups, minimum=minimum,
        min_days=min_days, round_trip_bps=round_trip_bps,
    )
