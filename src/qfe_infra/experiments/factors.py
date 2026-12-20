"""Predeclared single-factor trials on an archived train/validation prefix."""
from dataclasses import asdict, dataclass
import math

import pandas as pd

from ..factors import FactorEngine, compile_expression, preprocess
from ..research import chronological_split, daily_metrics, forward_returns, summarize
from ..universe import MarketPanel
from ..universe.membership import session_label
from .search import SearchSpace


@dataclass(frozen=True)
class FactorTrial:
    factor: str
    horizon: int = 5
    scale: str | None = "zscore"
    clip: str | None = "mad"

    def __post_init__(self):
        if not isinstance(self.factor, str) or not self.factor:
            raise ValueError("Expected a registered factor name")
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("Expected a positive integer horizon")
        if self.scale not in (None, "zscore", "rank") or self.clip not in (None, "mad"):
            raise ValueError("Unknown cross-sectional transform")


class TrialFailure(ValueError):
    """A deterministic research failure whose details are safe to report."""


def prepare(panel, trials, *, hypothesis, train_end, validation_end, embargo=0, groups=3,
            minimum=3, min_days=5, round_trip_bps=0., data_seed=None, source_kind="panel",
            expressions=None, search=None):
    """Freeze the inputs before computing any candidate scores or forward labels."""
    trials = tuple(trials)
    if not trials or not all(isinstance(t, FactorTrial) for t in trials):
        raise ValueError("Declare a nonempty family of FactorTrial configurations")
    if len(set(trials)) != len(trials):
        raise ValueError("Duplicate trial configuration")
    if not isinstance(hypothesis, str) or not hypothesis.strip():
        raise ValueError("Provide a research hypothesis")
    for key, value, low in (("embargo", embargo, 0), ("groups", groups, 2),
                            ("minimum", minimum, 2), ("min_days", min_days, 1)):
        if type(value) is not int or value < low:
            raise ValueError(f"Expected integer {key} >= {low}")
    if data_seed is not None and (type(data_seed) is not int or data_seed < 0):
        raise ValueError("Expected a nonnegative data seed")
    if source_kind not in ("panel", "synthetic", "snapshot"):
        raise ValueError("Unknown panel source")
    if (type(round_trip_bps) not in (int, float) or not math.isfinite(round_trip_bps)
            or round_trip_bps < 0):
        raise ValueError("Expected a finite nonnegative round-trip cost")
    train, end = session_label(train_end), session_label(validation_end)
    days = panel.sessions
    if train not in days or end not in days or not train < end < days[-1]:
        raise ValueError("Require ordered session boundaries with a reserved test period")
    registry = FactorEngine(panel).registry
    if search is not None:
        if not isinstance(search, SearchSpace) or expressions is not None:
            raise ValueError("Supply either a SearchSpace or explicit expressions")
        expressions = search.propose()
    if expressions is not None:
        if not isinstance(expressions, dict) or expressions.keys() - {t.factor for t in trials}:
            raise ValueError("Supply expressions only for declared trials")
        for name, source in expressions.items():
            registry.register(compile_expression(name, source))
    definitions = {t.factor: registry.get(t.factor).metadata() for t in trials}
    fields = {"observed", "eligible", "open", "close", "tradable", "div_cash", "split_factor"}
    for definition in definitions.values():
        fields.update(definition["inputs"])
    prefix = pd.concat({k: panel.history(k, as_of=end) for k in sorted(fields)}, axis=1)
    # Snapshot calendars can use seconds, which Parquet silently promotes to milliseconds.
    prefix.index = prefix.index.as_unit("us")
    settings = dict(
        kind="factor_ic_v1", hypothesis=hypothesis.strip(), source_kind=source_kind, data_seed=data_seed,
        source=panel.metadata, symbols=list(panel.symbols), definitions=definitions,
        calendar=[d.date().isoformat() for d in days],
        split=dict(train_end=train.date().isoformat(), validation_end=end.date().isoformat(),
                   embargo=embargo),
        transforms=dict(missing="keep", limit=3., eligible_only=True),
        metrics=dict(groups=groups, minimum=minimum), min_days=min_days,
        costs=dict(round_trip_bps=float(round_trip_bps), applies_to="top_group"),
        trials=[asdict(t) for t in trials],
    )
    if search is not None:
        settings["search"] = search.declaration()
    return settings, prefix


def restore(settings, prefix):
    """Restore the exact archived fields. The test period has calendar labels only."""
    columns = prefix.columns.get_level_values(0).unique()
    panel = MarketPanel({field: prefix[field] for field in columns}, settings["source"])
    calendar = pd.DatetimeIndex(settings["calendar"], tz="UTC").as_unit("us")
    end = session_label(settings["split"]["validation_end"])
    if (list(panel.symbols) != settings["symbols"]
            or not panel.sessions.equals(calendar[calendar <= end])):
        raise ValueError("Archived panel axes differ from the declaration")
    engine = FactorEngine(panel)
    for name, expected in settings["definitions"].items():
        if "expression" in expected:
            engine.registry.register(compile_expression(name, expected["expression"]))
        if engine.registry.get(name).metadata() != expected:
            raise ValueError("Factor definition changed")
    return engine


def evaluate(engine, settings, trial):
    """Score only mature train and validation labels, preserving empty dates."""
    panel = engine.panel
    end = panel.sessions[-1]
    h = trial.horizon
    try:
        split = chronological_split(settings["calendar"], **settings["split"], horizon=h)
    except ValueError as exc:
        raise TrialFailure(str(exc)) from exc
    labels = forward_returns(panel, (h,), as_of=end)[h]
    raw = engine.compute([trial.factor], as_of=end, eligible_only=True)
    values = preprocess(raw, clip=trial.clip, scale=trial.scale,
                        limit=settings["transforms"]["limit"], missing=settings["transforms"]["missing"])
    values = values.reindex(labels.index)
    blocks = split.reindex(labels.index.get_level_values("datetime"))
    tables, metrics = {}, {}
    for block in ("train", "validation"):
        sample = values.loc[blocks.eq(block).to_numpy()]
        daily = daily_metrics(sample, labels.loc[sample.index], **settings["metrics"])
        summary = summarize(daily).loc[trial.factor]
        count = int(summary.rank_ic_days)
        if count < settings["min_days"]:
            raise TrialFailure(f"Insufficient {block} Rank IC dates: {count} < {settings['min_days']}")
        top = daily[f"Q{settings['metrics']['groups']}"]
        daily["net_top"] = top - settings["costs"]["round_trip_bps"] / 10_000
        dates = daily.index.get_level_values("datetime")
        daily["maturity"] = panel.sessions[panel.sessions.get_indexer(dates) + h + 1]
        tables[block] = daily
        metrics[block] = {k: None if pd.isna(v) else float(v) for k, v in dict(
            rank_ic=summary.rank_ic, ic=summary.ic, coverage=summary.coverage,
            spread=summary.spread, top=top.mean(), net_top=daily.net_top.mean()).items()}
        metrics[block]["rank_ic_days"] = count
    return metrics, pd.concat(tables, names=["split"])
