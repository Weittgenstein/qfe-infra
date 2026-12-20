"""Publish a validation decision before opening any held-out observation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd

from .._reports import save_tables
from ..comparison.study import account_summary
from ..config import BacktestConfig
from ..factors import FactorEngine, audit_factors, compile_expression, preprocess
from ..ml import FeatureSpec
from ..ml.archive import save_forecast
from ..ml.models import ModelSpec, evaluate
from ..ml.replay import replay_forecast
from ..ml.rolling import refit_frozen
from ..research import forward_returns
from .archive import canonical, checksum, digest
from .discovery import read_plan, validate
from .registry import _exclusive


def _read_selection(folder, key):
    if not folder.is_dir():
        raise ValueError("Freeze validation before opening the holdout")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    files = {p.name: checksum(p) for p in folder.glob("*.csv")}
    files["summary.json"] = checksum(folder / "summary.json")
    if manifest != files:
        raise ValueError("Frozen selection checksum mismatch")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if summary["experiment_id"] != key:
        raise ValueError("Selection belongs to another experiment")
    return summary


def freeze(db, key):
    """Materialize one immutable decision per declaration, using only archived inputs."""
    spec, engine = db.inputs(key)
    plan, names = read_plan(spec)
    root = db.root / "selections"
    root.mkdir(exist_ok=True)
    folder = root / key
    with _exclusive(root / f"{key}.lock"):
        if folder.exists():
            _read_selection(folder, key)
            return folder
        db.run(key)
        attempts = db.replay(key)
        if not all(r["matched"] for r in attempts):
            raise ValueError("Registry replay did not reproduce the entire family")
        if any(r["status"] == "failed" and r["outcome"]["error"] != "TrialFailure"
               for r in attempts):
            raise ValueError("Unexpected factor trial failure")
        study = validate(db, key)
        features = plan.features(study.final)
        days = engine.panel.sessions
        audit = audit_factors(engine, names, cutoffs=days[[len(days) // 2, len(days) - 2]].unique(),
                              transform=lambda x: preprocess(x, clip=None, scale="rank"))
        for stage in audit["stages"].values():
            if any(item["status"] == "FAIL" or
                   (name in features.names and item["status"] != "PASS")
                   for name, item in stage.items()):
                raise ValueError("Historical prefix audit failed or selected candidate unverified")
        summary = dict(experiment_id=key, declaration=spec, winner=study.winner,
                       models=dict(baseline=[plan.baseline], augmented=list(features.names)),
                       known_through=days[-1].isoformat(), audit=audit,
                       primary_metric="paired_validation_mse")
        tables = dict(trials=db.comparison(key), screening=study.initial.decisions,
                      correlations=study.initial.correlations, overlap=study.initial.overlap,
                      partial_ic=study.initial.daily, tests=study.tests, validation=study.metrics,
                      validation_predictions=study.predictions, folds=study.folds,
                      fold_selection=study.selections, final_screening=study.final.decisions)
        with TemporaryDirectory(dir=root) as tmp:
            stage = save_tables(Path(tmp), summary, tables)
            manifest = {p.name: checksum(p) for p in stage.iterdir()}
            (stage / "manifest.json").write_text(canonical(manifest), encoding="utf-8")
            return stage.rename(folder)


def _bind_panel(panel, spec, archived, features):
    if (canonical(panel.metadata) != canonical(spec["source"])
            or list(panel.symbols) != spec["symbols"]
            or list(panel.sessions.strftime("%Y-%m-%d")) != spec["calendar"]):
        raise ValueError("Holdout source differs from the frozen declaration")
    engine = FactorEngine(panel)
    fields = {"eligible", "observed", "tradable", "open", "close", "div_cash", "split_factor"}
    for name in features:
        definition = spec["definitions"][name]
        if "expression" in definition:
            engine.registry.register(compile_expression(name, definition["expression"]))
        if engine.registry.get(name).metadata() != definition:
            raise ValueError("Frozen factor definition changed")
        fields.update(definition["inputs"])
    cutoff = archived.sessions[-1]
    for field in fields:
        current = panel.history(field, as_of=cutoff)
        # Match the Parquet archive's time unit without relaxing value or axis checks.
        current.index = current.index.as_unit("us")
        if not current.equals(archived.history(field, as_of=cutoff)):
            raise ValueError(f"Historical prefix changed for {field}")
    return engine


def open_holdout(db, key, panel, directory, *, changes=None):
    """Replay both prespecified accounts. Never use test losses to select the winner."""
    spec, archived = db.inputs(key)
    plan, _ = read_plan(spec)
    folder = db.root / "selections" / key
    sealed = _read_selection(folder, key)
    if sealed["declaration"] != spec:
        raise ValueError("Frozen declaration mismatch")
    engine = _bind_panel(panel, spec, archived.panel, sealed["models"]["augmented"])
    config = BacktestConfig(directory, panel.symbols, alignment="union", sessions=panel.sessions,
                            slippage_bps=plan.slippage_bps, universe_changes=changes)
    validation = pd.read_csv(folder / "validation.csv", index_col=0)
    forecasts, accounts, summary = {}, {}, {}
    for label, names in sealed["models"].items():
        forecasts[label] = run = refit_frozen(
            engine, FeatureSpec(tuple(names), scale="rank"), ModelSpec("ridge", alpha=plan.ridge),
            **spec["split"], known_through=pd.Timestamp(sealed["known_through"]),
            validation=validation, horizon=plan.horizon, refit_every=plan.refit_every,
            minimum=plan.minimum)
        accounts[label] = replay = replay_forecast(
            config, run, engine, k=plan.k, frequency=plan.frequency, cash_reserve=plan.cash_reserve)
        summary[label] = account_summary(replay.result, replay.audit, config.periods_per_year)
    left, right = (accounts[name].result for name in ("baseline", "augmented"))
    if (not left.equity.index.equals(right.equity.index)
            or not left.rebalances.datetime.equals(right.rebalances.datetime)):
        raise ValueError("Mismatched holdout decision calendars")

    # Score the intersection after trading. Never use realized labels to size orders.
    paired = pd.concat({k: v.predictions.prediction for k, v in forecasts.items()}, axis=1,
                       join="inner")
    actual = forward_returns(panel, [plan.horizon])[plan.horizon].loc[paired.index]
    metrics = {k: evaluate(paired[k], actual, minimum=plan.minimum) for k in forecasts}
    tables = dict(accounts=pd.DataFrame(summary).T, metrics=pd.DataFrame(metrics).T,
                  paired=paired.assign(actual=actual))
    sessions = forecasts["baseline"].sessions
    report = dict(experiment_id=key, selection_sha256=digest(sealed), winner=sealed["winner"],
                  models=sealed["models"], first=sessions[0].isoformat(),
                  last=sessions[-1].isoformat(), sessions=len(sessions))
    root = db.root / "holdouts"
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = save_tables(Path(tmp), report, tables)
        for label, replay in accounts.items():
            book = replay.result.save(stage).rename(stage / label)
            replay.audit.to_csv(book / "audit.csv")
            replay.targets.to_csv(book / "targets.csv")
            save_forecast(forecasts[label], book).rename(book / "forecast")
        return stage.rename(root / uuid4().hex)
