from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from qfe_infra.learning.mdp import (HORIZON, backward, check_policy, hidden_rollout, learn,
                                       mdp_study, rule, sample, shocks)


def test_exact_values_against_action_tree_and_closed_form():
    optimum, q = backward()
    assert optimum[0].mean() == pytest.approx(5-.2*(.5+4*.25))
    np.testing.assert_array_equal(q.argmax(axis=2), [[0, 0, 1, 1]]*5)
    values, _ = backward(rule(.6))
    for state in range(4):
        result = 0.
        for switches in product((False, True), repeat=4):
            for matches in product((False, True), repeat=5):
                regime, x = divmod(state, 2)
                chance, reward = 1., 0.
                for t, match in enumerate(matches):
                    if t:
                        regime ^= switches[t-1]
                        chance *= .25 if switches[t-1] else .75
                    action = regime if match else 1-regime
                    chance *= .6 if match else .4
                    reward += (1 if match else -1)-.2*(action != x)
                    x = action
                result += chance*reward
        assert result == pytest.approx(values[0, state])


def test_td_policy_and_q_control_on_untouched_paths():
    report, tables = mdp_study()
    assert len(tables["values"]) == 3*HORIZON*4
    for row in report["runs"]:
        assert row["td_error"] < .1
        assert row["q_error"] < .02
        assert row["action_errors"] == row["gap"] == 0.
    assert abs(report["hidden_history"]["mean"]-1.75) < .08
    assert abs(report["hold"]["mean"]) < .1
    assert report["information_value"] > 2.


def test_hidden_regime_and_mask_do_not_leak_through_reward_or_state():
    def inspect(bits):
        trace = []

        def decide(obs):
            trace.append(asdict(obs))
            return obs.position

        hidden_rollout(decide, [bits], [0])
        return trace
    a, b = inspect([1, 1, 1, 1, 1]), inspect([1, 1, 0, 0, 0])
    assert a[:3] == b[:3] and a[3:] != b[3:]
    assert all(set(x) == {"step", "position", "last_reward", "mask"} and x["mask"] == (True, True) for x in a+b)
    with pytest.raises(ValueError):
        hidden_rollout(lambda _: 2, [[0]], [1])


def test_terminal_transition_has_no_bootstrap():
    log = sample(rule(.5), 2048, 2000)
    td, q = learn(log, batch=2048)
    for s in range(4):
        assert td[-1, s] == pytest.approx(log.reward[log.state[:, -1] == s, -1].mean())
        for a in (0, 1):
            assert q[-1, s, a] == pytest.approx((1 if s//2 == a else -1)-.2*(s % 2 != a))
    with pytest.raises(ValueError):
        learn(log, batch=99)
    with pytest.raises(ValueError):
        replace(log, state=log.state[:, :-1])


@pytest.mark.parametrize("p", [1.2, -.1, float("nan")])
def test_invalid_policy(p):
    with pytest.raises(ValueError):
        rule(p)
    with pytest.raises(ValueError):
        check_policy(np.full((HORIZON, 4, 2), .2))


def test_mdp_cli(tmp_path):
    cmd = [sys.executable, "examples/learning_basics.py", "--study", "mdp", "--output-dir", tmp_path]
    path = Path(subprocess.check_output(cmd, text=True).strip())
    meta = json.loads(path.read_text())
    assert meta["mdp"]["test_paths"] == 8192
    assert (path.parent/"values.csv").exists()
