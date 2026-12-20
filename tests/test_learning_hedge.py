import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from qfe_infra.joint.revaluation import revalue
from qfe_infra.learning import hedge as h


def test_compare_every_mark_and_cashflow_to_phase18():
    s = h.scenarios(12, 42)
    result = h.settle(s, 100*s.delta)
    assert set(result["delivery"]) == {0., -100.}
    for i, path in enumerate(h.physical_paths(h.MODEL, h.DATES, paths=12, seed=42)):
        ledger, marks = revalue(path, [h.CALL])
        np.testing.assert_allclose(marks.price.iloc[:-1], s.mark[i], atol=1e-12)
        for k, field in (("inventory", "shares"), ("nav", "nav"), ("trades", "trade"), ("cash", "cash")):
            np.testing.assert_allclose(result[k][i], ledger[field].iloc[1:], atol=1e-8, rtol=0)
        expected = h.CAPITAL*np.exp(path.rate.iloc[:-1].sum()/365)-ledger.nav.iloc[-1]
        assert result["loss"][i] == pytest.approx(expected, abs=1e-8)
        assert result["fees"][i] == pytest.approx(ledger.commission.sum()+ledger.contract_fees.sum())


def test_policy_gradient_and_score_function():
    s = h.scenarios(32, 782)
    rng = np.random.default_rng(49)
    theta = rng.normal(size=(7, h.WIDTH))*.18
    direction = rng.normal(size=theta.shape)
    noise = rng.normal(size=s.delta.shape)
    for eps in (None, noise):
        loss, grad = h.gradient(s, theta, eps)
        target = h.policy(s, theta, eps)[0]
        costs = (h.settle(s, target)["loss"]/100)**2
        assert loss == pytest.approx(costs.mean())
        def objective(t):
            if eps is None:
                return h.gradient(s, t)[0]
            # Fixed sampled latent actions. Differentiate Gaussian log likelihood only.
            def mean_shift(parameters):
                return np.tanh(s.features @ parameters[:-1]) @ parameters[-1]
            residual = noise+(mean_shift(theta)-mean_shift(t))/h.EXPLORATION
            advantage = (costs-costs.mean())*len(costs)/(len(costs)-1)
            return -.5*np.mean(advantage*(residual**2).sum(axis=1))
        step = 1e-5*direction
        diff = (objective(theta+step)-objective(theta-step))/2e-5
        assert np.sum(grad*direction) == pytest.approx(diff, abs=1e-6)


def test_future_shocks_do_not_change_orders():
    s = h.scenarios(8, 43)
    for hedge in [100*s.delta, h.policy(s, np.full((7, h.WIDTH), .2))[0]]:
        before = h.settle(s, hedge)
        s.opening[:, 3] += 1.
        after = h.settle(s, hedge)
        np.testing.assert_array_equal(before["nav"][:, :2], after["nav"][:, :2])
        np.testing.assert_array_equal(before["trades"][:, :3], after["trades"][:, :3])
        assert not np.allclose(before["cash"][:, 2], after["cash"][:, 2])
    with pytest.raises(ValueError):
        h.settle(s, -hedge)


def test_hedge_training_freeze_and_account_parity():
    d, t = h.hedge_study()
    _, other = h.hedge_study(test_seed=9847)
    assert d["max_error"] < 1e-7 and not d["failures"]
    assert len(t["history"]) == 2*h.UPDATES*len(h.SEEDS)
    pd.testing.assert_frame_equal(t["weights"], other["weights"])
    assert not other["outcomes"].loss.equals(t["outcomes"].loss)
    for key, row in t["metrics"].iterrows():
        losses = t["outcomes"].xs(key, level=["estimator", "seed"]).loss
        assert row.rms == pytest.approx(np.sqrt(np.mean(losses**2)))
        assert row.tail_mean == pytest.approx(losses[losses >= losses.quantile(.95)].mean())


def test_offline_control_cli(tmp_path):
    result = subprocess.check_output([sys.executable, "examples/learning_control.py", "--study", "hedge",
                                      "--output-dir", tmp_path], text=True)
    path = Path(result.strip())
    assert set(json.loads(path.read_text())) == {"inputs", "versions", "hedge"}
    assert (path.parent/"hedge_ledger.csv").is_file()
