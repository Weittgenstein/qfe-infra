import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from qfe_infra.experiments import FactorTrial, Registry
from qfe_infra.experiments import factors, registry
from qfe_infra.factors import FactorEngine
from qfe_infra.research import chronological_split, daily_metrics, forward_returns
from qfe_infra.research.demo import demo
from qfe_infra.universe import MarketPanel


FAMILY = [FactorTrial("REV_5", 3, None, None), FactorTrial("MOM_252_21"), FactorTrial("VOL_20")]


@pytest.fixture
def study(tmp_path):
    panel = demo(tmp_path, seed=81, count=6, periods=120)
    settings = dict(hypothesis="Do the prior returns predict relative returns?", data_seed=81,
                    train_end=panel.sessions[69], validation_end=panel.sessions[95],
                    round_trip_bps=12, embargo=2)
    return Registry(tmp_path / "study"), panel, settings


def test_atomic_declaration_idempotence_and_fingerprints(study, monkeypatch):
    db, panel, options = study
    monkeypatch.setattr(FactorEngine, "compute", lambda *a, **kw: pytest.fail("premature evaluation"))
    key = db.declare(panel, FAMILY, **options)
    assert db.declare(panel, FAMILY, **dict(reversed(list(options.items())))) == key
    assert db.history(key) == [] and len(db.catalog()) == 1
    planned = db.comparison(key)
    assert planned.factor.tolist() == [t.factor for t in FAMILY]
    assert planned.config_hash.nunique() == 3 and planned.status.eq("pending").all()
    spec = db.describe(key)
    assert spec["data_seed"] == 81 and spec["costs"]["round_trip_bps"] == 12
    assert spec["definitions"]["REV_5"]["version"] == 1
    assert spec["source"]["sources"]["DEMO00"]["sha256"] == panel.metadata["sources"]["DEMO00"]["sha256"]
    assert len(spec["revision"]["package_sha256"]) == 64 and "numpy" in spec["revision"]["versions"]
    spec["trials"].clear()
    assert len(db.describe(key)["trials"]) == 3
    for update in [dict(round_trip_bps=15), dict(data_seed=2), dict(hypothesis="another test")]:
        assert db.declare(panel, FAMILY, **(options | update)) != key
    assert db.declare(panel, FAMILY[::-1], **options) != key
    assert len(list((db.root / "inputs").glob("*.parquet"))) == 1


def test_reject_invalid_family_before_execution(study):
    db, panel, options = study
    for bad in ([], [FAMILY[0]] * 2, ["REV_5"]):
        with pytest.raises(ValueError):
            db.declare(panel, bad, **options)
    for update in [dict(hypothesis=" "), dict(embargo=-1), dict(data_seed=True), dict(min_days=0),
                   dict(validation_end=panel.sessions[-1]), dict(round_trip_bps=np.nan)]:
        with pytest.raises(ValueError):
            db.declare(panel, FAMILY, **(options | update))
    with pytest.raises(KeyError, match="Unknown factor"):
        db.declare(panel, [FactorTrial("BAD")], **options)
    with pytest.raises(ValueError):
        FactorTrial("REV_1", horizon=True)
    assert db.catalog() == []


def test_no_holdout_values_and_direct_daily_reference(study, monkeypatch):
    db, panel, options = study
    end, train = options["validation_end"], options["train_end"]
    original = MarketPanel.history

    def guard(self, field, *, as_of):
        assert as_of <= end
        return original(self, field, as_of=as_of)

    monkeypatch.setattr(MarketPanel, "history", guard)
    key = db.declare(panel, FAMILY, **options)
    spec = db.describe(key)
    prefix = pd.read_parquet(db.root / "inputs" / (spec["input_sha256"] + ".parquet"))
    assert prefix.index[-1] == end and len(prefix) == 96
    assert len(spec["calendar"]) == 120
    run = db.run(key, limit=1)[0]
    daily = pd.read_parquet(db.root / "daily" / (run["outcome"]["daily_sha256"] + ".parquet"))
    assert set(daily.index.get_level_values("split")) == {"train", "validation"}
    assert daily.loc["train"].maturity.max() == train
    assert daily.loc["validation"].maturity.max() == end
    assert daily.loc["validation"].index[0][0] == panel.sessions[72]
    np.testing.assert_allclose(daily.net_top, daily.Q3 - .0012, equal_nan=True)
    split = chronological_split(panel.sessions, train_end=train, validation_end=end, embargo=2, horizon=3)
    x = FactorEngine(panel).compute(["REV_5"], as_of=end)
    x = x.loc[x.index.get_level_values(0).isin(split[split == "validation"].index)]
    y = forward_returns(panel, (3,), as_of=end).loc[x.index, 3]
    reference = daily_metrics(x, y, minimum=3, groups=3)
    np.testing.assert_allclose(daily.loc["validation", "rank_ic"], reference.rank_ic)
    metrics = run["outcome"]["metrics"]["validation"]
    assert metrics["rank_ic"] == pytest.approx(reference.rank_ic.mean())
    assert metrics["net_top"] == pytest.approx(reference.Q3.mean() - .0012)


def test_future_revision_changes_provenance_only(study, tmp_path):
    db, panel, options = study
    key = db.declare(panel, FAMILY, **options)
    file = tmp_path / "DEMO00.csv"
    text = file.read_text().splitlines()
    fields = text[-1].split(",")
    fields[-1] = "0"
    file.write_text("\n".join(text[:-1] + [",".join(fields)]) + "\n")
    revised = MarketPanel.from_csv(tmp_path, panel.symbols)
    other = db.declare(revised, FAMILY, **options)
    assert other != key
    assert db.describe(key)["input_sha256"] == db.describe(other)["input_sha256"]
    assert [r["outcome_hash"] for r in db.run(key)] == [r["outcome_hash"] for r in db.run(other)]


def test_resume_and_reproduction_of_success_and_failure(study, tmp_path):
    db, panel, options = study
    key = db.declare(panel, FAMILY, **options)
    initial = db.run(key, limit=2)
    assert [x["status"] for x in initial] == ["succeeded", "failed"]
    assert "Insufficient train" in initial[1]["outcome"]["reason"]
    with pytest.raises(ValueError, match="Complete"):
        db.replay(key)
    assert db.comparison(key).status.tolist() == ["succeeded", "failed", "pending"]
    db = Registry(db.root)
    assert [x["number"] for x in db.run(key)] == [3]
    assert not db.run(key)
    retried, = db.run(key, retry_failed=True)
    assert retried["mode"] == "retry" and retried["reference_id"] == initial[1]["id"]
    assert retried["matched"]
    replay = db.replay(key)
    assert [r["reference_id"] for r in replay] == [r["id"] for r in db.history(key)[:3]]
    assert all(r["matched"] for r in replay)
    assert replay[1]["status"] == "failed"
    comparison = db.comparison(key)
    assert comparison.attempts.tolist() == [2, 3, 2]
    assert comparison.replay_match.all()
    assert pd.isna(comparison.loc[2, "validation_rank_ic"])
    report = db.export(key)
    assert db.export(key) != report
    contents = json.loads((report / "summary.json").read_text())
    assert contents["declaration"] == db.describe(key)
    assert contents["runs"] == db.history(key)
    assert len(pd.read_csv(report / "comparison.csv")) == 3


def test_failed_replay_never_overwrites_the_reference(study, monkeypatch):
    db, panel, options = study
    key = db.declare(panel, FAMILY, **options)
    original = db.run(key)
    evaluator = factors.evaluate

    def drift(engine, spec, trial):
        if trial == FAMILY[1]:
            raise factors.TrialFailure("different reason")
        metrics, frame = evaluator(engine, spec, trial)
        if trial == FAMILY[0]:
            frame.iloc[0, 0] += 1
        return metrics, frame

    monkeypatch.setattr(factors, "evaluate", drift)
    replay = db.replay(key)
    assert [r["matched"] for r in replay] == [False, False, True]
    assert db.history(key)[:3] == original
    assert db.comparison(key).run_id.tolist() == [r["id"] for r in original]


def test_interrupt_and_exclusive_worker_recovery(study, monkeypatch):
    db, panel, options = study
    key = db.declare(panel, FAMILY, **options)

    def stop(*args):
        with pytest.raises(RuntimeError, match="already running"):
            Registry(db.root).run(key)
        assert db.history(key)[0]["status"] == "running"
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(factors, "evaluate", stop)
        with pytest.raises(KeyboardInterrupt):
            db.run(key)
    assert db.history(key)[0]["status"] == "interrupted"
    # A killed process leaves a running row but releases its OS lock.
    with sqlite3.connect(db.root / "registry.sqlite3") as connection:
        connection.execute("UPDATE runs SET status='running', finished_at=NULL")
    assert len(db.run(key)) == 3
    assert [r["status"] for r in db.history(key)] == ["interrupted", "succeeded", "failed", "succeeded"]


def test_unexpected_trial_error_keeps_family_and_hides_raw_message(study, monkeypatch):
    db, panel, options = study
    key = db.declare(panel, FAMILY, **options)
    evaluate = factors.evaluate

    def fail_once(engine, spec, trial):
        if trial == FAMILY[0]:
            raise RuntimeError("private path in a library exception")
        return evaluate(engine, spec, trial)

    monkeypatch.setattr(factors, "evaluate", fail_once)
    attempts = db.run(key)
    assert attempts[0]["outcome"]["error"] == "RuntimeError"
    assert "private path" not in json.dumps(db.history(key))
    assert attempts[-1]["status"] == "succeeded"
    assert all(r["matched"] for r in db.replay(key))


@pytest.mark.parametrize("target", ["inputs", "daily", "environment", "trials", "runs"])
def test_drift_or_corruption_blocks_replay_before_new_attempt(study, monkeypatch, target):
    db, panel, options = study
    key = db.declare(panel, FAMILY[:1], **options)
    db.run(key)
    if target in ("inputs", "daily"):
        next((db.root / target).glob("*.parquet")).write_bytes(b"changed")
    elif target == "environment":
        rev = registry.revision()
        monkeypatch.setattr(registry, "revision", lambda: dict(rev, package_sha256="changed"))
    else:
        with sqlite3.connect(db.root / "registry.sqlite3") as connection:
            if target == "trials":
                connection.execute("UPDATE trials SET config='{}'")
            else:
                connection.execute("UPDATE runs SET outcome='{}'")
    with pytest.raises(ValueError, match="corrupt|changed|checksum"):
        db.replay(key)
    with sqlite3.connect(db.root / "registry.sqlite3") as connection:
        assert connection.execute("SELECT count(*) FROM runs").fetchone()[0] == 1


def test_limited_batch_retains_original_numbers_across_restarts(study):
    db, panel, options = study
    key = db.declare(panel, FAMILY, **options)
    calls = 0

    def guard():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise TimeoutError

    with pytest.raises(TimeoutError):
        db.run_batch(key, "first", limit=2, before_attempt=guard)
    assert len(db.history(key)) == 1
    resumed = Registry(db.root).run_batch(key, "first", limit=2)
    assert [r["number"] for r in resumed] == [1, 2]
    assert db.run_batch(key, "first", limit=2) == resumed == db.history(key)
    with pytest.raises(ValueError, match="different parameters"):
        db.run_batch(key, "first", limit=1)
    assert [r["number"] for r in db.run_batch(key, "rest")] == [3]
    assert db.run_batch(key, "first", limit=2) == resumed
    with pytest.raises(ValueError, match="full family"):
        db.run_batch(key, "partial", replay=True, limit=1)


def test_replay_batch_reconciles_interruption_and_lost_result(study, monkeypatch):
    db, panel, options = study
    key = db.declare(panel, FAMILY, **options)
    original = db.run(key)
    evaluate = factors.evaluate

    def stop(engine, spec, trial):
        if trial == FAMILY[1]:
            raise KeyboardInterrupt
        return evaluate(engine, spec, trial)

    with monkeypatch.context() as patch:
        patch.setattr(factors, "evaluate", stop)
        with pytest.raises(KeyboardInterrupt):
            db.run_batch(key, "verify", replay=True)
    assert [r["status"] for r in db.history(key)[3:]] == ["succeeded", "interrupted"]
    result = Registry(db.root).run_batch(key, "verify", replay=True)
    assert [r["reference_id"] for r in result] == [r["id"] for r in original]
    assert all(r["matched"] for r in result)
    assert db.run_batch(key, "verify", replay=True) == result
    assert len(db.history(key)) == 7
    assert len(db.replay(key)) == 3
