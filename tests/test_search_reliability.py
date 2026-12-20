from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest

from qfe_infra.experiments import FactorTrial, Registry
from qfe_infra.experiments.archive import canonical, checksum
from qfe_infra.experiments.holdout import open_holdout
from qfe_infra.experiments.reliability import ReliabilityPlan, declare, freeze, verify_frozen
from qfe_infra.research.demo import demo
from qfe_infra.universe import MarketPanel


@pytest.fixture
def design(tmp_path):
    panel = demo(tmp_path, count=6, periods=225, seed=2525)
    db = Registry(tmp_path / "experiments")
    trials = (FactorTrial("REV_5", 3), FactorTrial("MOM_20", 3))
    args = dict(train_end=panel.sessions[79], validation_end=panel.sessions[196],
                hypothesis="Positive net validation return", plan=ReliabilityPlan(paths=7),
                source_kind="synthetic", data_seed=2525)
    return db, panel, trials, args


def test_fixed_schedule_and_inputs(design, monkeypatch):
    db, panel, trials, args = design
    cutoff = args["validation_end"]
    days = panel.sessions
    original = MarketPanel.history

    def guard(self, field, *, as_of):
        assert as_of <= cutoff
        return original(self, field, as_of=as_of)

    monkeypatch.setattr(MarketPanel, "history", guard)
    key = declare(db, panel, trials, **args)
    assert not db.history(key)
    spec, engine = db.inputs(key)
    p = spec["protocol"]
    assert (p["trials"], p["validation_observations"], p["walk_forward_gap"]) == (2, 37, 2)
    assert engine.panel.sessions[-1] == cutoff
    assert p["nulls"]["dependent"] == dict(ar=.3, rho=.5, seed=2502)
    assert p["plan"]["paths"] == 7
    for change in ({"ar": .1}, {"embargo": 1}, {"seed": 13}, {"lags": 2}, {"round_trip_bps": 0}):
        other = args | {"plan": replace(args["plan"], **change)}
        assert declare(db, panel, trials, **other) != key
    assert declare(db, panel, trials[::-1], **args) != key
    assert declare(db, panel, trials, preregistration={"paper": 1}, **args) != key
    # Keep provenance identical and replace every future mark in memory.
    panel._fields["open"].loc[days[197]:] *= 50
    panel._fields["close"].loc[days[197]:] = np.nan
    assert declare(db, panel, trials, **args) == key
    db.run(key, limit=1)
    folder = freeze(db, key)
    summary = verify_frozen(db, key, expected_sha256=folder.name)
    assert summary["holdout"] == p["holdout"] == "sealed"
    assert not (db.root / "selections").exists()
    with pytest.raises(ValueError, match="discovery study"):
        open_holdout(db, key, panel, db.root)
    assert len(db.history(key)) == 4 and all(r["matched"] for r in db.history(key)[2:])
    assert freeze(db, key) == folder and len(db.history(key)) == 4
    assert summary["known_through"] == cutoff.date().isoformat()
    schedule = pd.read_csv(folder / "schedule.csv")
    expected_pos = np.arange(82, 193, 3)
    for k, delta in (("signal", 0), ("entry", 1), ("maturity", 4)):
        assert (pd.to_datetime(schedule[k]) == days[expected_pos+delta]).all()
    assert (pd.to_datetime(schedule.maturity.iloc[:-1]).array ==
            pd.to_datetime(schedule.entry.iloc[1:]).array).all()
    sample = pd.read_csv(folder / "returns.csv", index_col=0, parse_dates=True)
    assert list(sample.columns) == [t.factor for t in trials]
    assert (sample.index == days[expected_pos+4]).all()
    # Rebuild the first top-tercile return directly from raw opens and past prices.
    prices = panel.history("close", as_of=days[82])
    scores = -(prices.iloc[-1]/prices.iloc[-6]-1)
    top = scores.nlargest(2).index
    opens = panel.history("open", as_of=days[86])[top]
    expected = (opens.iloc[-1]/opens.iloc[-4]-1).mean()-.001
    assert sample.iloc[0].REV_5 == pytest.approx(expected, abs=1e-14)
    ratios = sample.mean()/sample.std()
    assert summary["diagnostics"]["winner"] == ratios.idxmax()
    assert summary["diagnostics"]["sharpe"] == pytest.approx(ratios.max())
    walks = pd.read_csv(folder / "walk_forward.csv")
    for row in walks.itertuples():
        test_maturity = days.get_loc(pd.Timestamp(row.test_start))
        signal = test_maturity - trials[0].horizon - 1
        assert days.get_loc(pd.Timestamp(row.train_end)) < signal - args["plan"].embargo
    for scenario in ("iid", "dependent"):
        assert len(pd.read_csv(folder / f"null_{scenario}.csv")) == 7
    with pytest.raises(ValueError, match="pin"):
        verify_frozen(db, key, expected_sha256="0"*64)
    # Replacing both a report and its local manifest cannot change the registry pin.
    (folder / "returns.csv").write_text("replaced")
    manifest = folder / "manifest.json"
    replacement = json.loads(manifest.read_text())
    replacement["files"]["returns.csv"] = checksum(folder / "returns.csv")
    manifest.write_text(canonical(replacement))
    with pytest.raises(ValueError, match="checksum"):
        freeze(db, key)


@pytest.mark.parametrize("bad", [dict(seed=True), dict(paths=0), dict(blocks=5),
                                 dict(round_trip_bps=np.nan), dict(alpha=.5), dict(lags=-1),
                                 dict(ar=1.), dict(rho=-.1), dict(embargo=2.5)])
def test_declaration_limits(bad):
    with pytest.raises(ValueError):
        ReliabilityPlan(**bad)


def test_refuse_retrofitting_and_mixed_families(design):
    db, panel, trials, args = design
    for family in (trials[:1], (trials[0], trials[0]), (trials[0], FactorTrial("MOM_20", 1))):
        with pytest.raises(ValueError):
            declare(db, panel, family, **args)
    with pytest.raises(ValueError, match="Insufficient"):
        declare(db, panel, trials, **(args | {"validation_end": panel.sessions[130]}))
    assert db.catalog() == []
    args.pop("plan")
    plain = db.declare(panel, trials, **args)
    with pytest.raises(ValueError, match="Phase 25"):
        freeze(db, plain)
    assert not db.history(plain)


def test_failed_candidate_retained_and_no_score(design):
    db, panel, trials, args = design
    key = declare(db, panel, (*trials, FactorTrial("MOM_252_21", 3)), **args)
    with pytest.raises(ValueError, match="failed"):
        freeze(db, key)
    assert [r["status"] for r in db.history(key)] == ["succeeded", "succeeded", "failed"] * 2
    with pytest.raises(ValueError, match="pin"):
        verify_frozen(db, key)


@pytest.mark.parametrize("issue", ["missing", "late", "mismatch"])
def test_no_dropping_dates_or_ignoring_bad_replays(design, monkeypatch, issue):
    db, panel, trials, args = design
    key = declare(db, panel, trials, **args)
    db.run(key)
    if issue == "mismatch":
        db.replay(key)
        with db._db() as conn:
            conn.execute("UPDATE runs SET matched=0 WHERE id=3")
    else:
        original = db.daily

        def broken(*args):
            frame = original(*args)
            i = np.flatnonzero(frame.index.get_level_values("split") == "validation")[0]
            if issue == "missing":
                frame.iloc[i, frame.columns.get_loc("net_top")] = np.nan
            else:
                frame.iloc[i, frame.columns.get_loc("maturity")] = panel.sessions[-1]
            return frame

        monkeypatch.setattr(db, "daily", broken)
    with pytest.raises(ValueError, match="misdated|mismatched"):
        freeze(db, key)
    assert not list((db.root / "reliability").rglob("summary.json"))
