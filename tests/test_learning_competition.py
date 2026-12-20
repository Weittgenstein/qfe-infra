import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from qfe_infra.economics.crowding import calibration
from qfe_infra.learning import competition as c


@pytest.mark.parametrize("action,rule", [(0, "fixed"), (1, "adaptive")])
def test_book_benchmarks_reproduce_20c(action, rule):
    supply, demand = [2, 6, 1, 2, 4, 5, 1, 2], [3]*8
    old = c.book.book_session(supply, demand, rule)
    session, _ = c.book_game(supply, demand, "adaptive", np.full((2, 4), action))
    assert session.accounts == old.accounts and session.fills == old.fills
    assert session.tape == old.tape


def test_book_action_only_uses_delivered_messages():
    rule = np.array([[2, 2, 1, 0], [2, 1, 1, 0]])
    a, _ = c.book_game([3]*8, [2]*8, "adaptive", rule)
    b, _ = c.book_game([3]*5+[4]*3, [2]*4+[6]*4, "adaptive", rule)
    def prefix(session):
        return [r for r in session.requests if r["send_ns"] < 4*20+7]
    assert prefix(a) == prefix(b) and a.fills != b.fills
    with pytest.raises(ValueError):
        c.book_game([3]*8, [2]*8, "adaptive", rule+3)


@pytest.mark.parametrize("opponent", c.OPPONENTS)
def test_crowd_causality_and_unilateral_impact(opponent):
    x = np.linspace(-1, .2, c.pop.STEPS)
    shocks = .1*x
    a = c.crowd_game(x, shocks, opponent)
    x2, e2 = x.copy(), shocks.copy()
    x2[6:] = -1.
    e2[5:] = .2
    b = c.crowd_game(x2, e2, opponent)
    np.testing.assert_array_equal(a.features[:6], b.features[:6])
    np.testing.assert_array_equal(a.other_speed[:, :6], b.other_speed[:, :6])
    theta = np.array([.04, .1, .02, .2])
    before, base, _ = c._run(a, a.fixed)
    after, altered, _ = c._run(a, a.fixed+a.features @ theta)
    shift = calibration()["impact"]*c.pop.DT*np.cumsum(a.features @ theta)/len(c.pop.COHORTS)
    np.testing.assert_allclose(after["next_mid"]-before["next_mid"], shift, atol=1e-12)
    rest = np.arange(len(c.pop.COHORTS)) != c.FOCAL
    np.testing.assert_array_equal(altered["inventory"][rest], base["inventory"][rest])
    assert np.max(abs(altered["wealth"][rest]-base["wealth"][rest])) > 0


def test_quadratic_policy_improves_training_objective():
    theta, initial, fitted = c.train_crowd(8439, "fixed")
    assert initial > fitted
    episodes = c._crowds(8439, c.TRAIN, "fixed")
    def score(t):
        return np.mean([c._crowd_metrics(ep, ep.fixed+ep.features @ t)["cost"] for ep in episodes])
    assert score(theta) == pytest.approx(fitted)
    for bump in np.eye(4)*.05:
        assert fitted < min(score(theta+bump), score(theta-bump))


def test_freeze_before_cross_play(monkeypatch):
    monkeypatch.setattr(c, "TRAIN", 8)
    monkeypatch.setattr(c, "TEST", 4)
    monkeypatch.setattr(c, "SEEDS", (9381,))
    _, t = c.competition_study()
    _, changed = c.competition_study(test_seed=716)
    pd.testing.assert_frame_equal(t["training"], changed["training"])
    pd.testing.assert_frame_equal(t["book_values"], changed["book_values"])
    assert not changed["shocks"].equals(t["shocks"])
    frozen = t["book_values"].query("opponent == 'fixed' and chosen").action.to_numpy().reshape(2, 4)
    shocks = t["shocks"].loc[0]
    session, _ = c.book_game(shocks.supply.tolist(), shocks.demand.tolist(), "adaptive", frozen)
    row = t["book"].loc["adaptive", 0, "transfer_9381"]
    assert -session.accounts["buyer"]["equity"] == row.cost
    mids = [(x.book.asks[0][0]+x.book.bids[0][0])/2 for x in session.observations if x.trader == "observer"]
    assert row.price_mse == pytest.approx(np.mean((mids-shocks.latent.to_numpy())**2))


def test_evaluation_uses_paired_paths(tmp_path):
    cmd = [sys.executable, "examples/learning_competition.py", "--output-dir", tmp_path]
    p = Path(subprocess.check_output(cmd, text=True).strip())
    report = json.loads(p.read_text())
    assert report["ce8"]["finite_gain"] == pytest.approx(.000189772473949)
    assert not report["failures"]
    for key in ("crowd", "book"):
        df = pd.read_csv(p.parent/f"{key}.csv")
        assert len(df) == c.TEST*2*(2+2*len(c.SEEDS))
        for row in pd.read_csv(p.parent/f"{key}_deviations.csv").itertuples():
            arms = df.loc[df.opponent == row.opponent].pivot(index="path", columns="policy", values="cost")
            gains = arms[str(row.learned)]-arms[row.deviation]
            assert gains.mean() == pytest.approx(row.gain)
            assert gains.sem() == pytest.approx(row.paired_se)
