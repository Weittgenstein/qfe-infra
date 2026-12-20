import numpy as np
import pandas as pd
import pytest

from qfe_infra.control import Preferences
from qfe_infra.control.costs import Band
from qfe_infra.learning import welfare as w


def test_constraint_accounting_and_additive_limit():
    additive = Preferences(2., .04, 1.)
    recursive = Preferences(2., .04, 1., .5)
    for ids in (w.estimate(additive, 921), [76, 0, 53, 32, 22]):
        a, outcomes = w.evaluate(additive, ids)
        b, _ = w.evaluate(recursive, ids)
        assert a == pytest.approx(b)
        utility = additive.terminal(a["equivalent"])
        for _ in range(2):
            utility = additive.step(a["equivalent"], 1., [utility], [1.])
        assert utility == pytest.approx(a["utility"])
        for leaf in outcomes.itertuples():
            wealth, risky, fees = w.INITIAL, 0., 0.
            for idx, branch in [(ids[0], leaf.first), (ids[leaf.first+1], leaf.second)]:
                c, x = w.ACTIONS[idx]
                remainder = wealth*(1-c)
                trade = Band(x, x, w.COST).execute(remainder, risky/remainder)
                fees += trade.fee
                risky = (risky+trade.trade)*w.GROSS[branch]
                wealth = trade.cash+risky+w.WAGE[branch]
            assert fees == pytest.approx(leaf.fees)
            assert wealth-w.DEBT == pytest.approx(leaf.terminal_surplus)


def test_recursive_lottery_is_conditional_and_preference_parameters_separate():
    pref = Preferences(2., .04, 1., .75)
    ids = w.estimate(pref, 921)
    metrics, leaves = w.evaluate(pref, ids)
    v = leaves.terminal_utility.to_numpy().reshape(4, 4)
    future = leaves.later_consumption.to_numpy()[::4]
    continuation = [pref.step(c, 1., values, w.PROB) for c, values in zip(future, v)]
    expected = pref.step(leaves.initial_consumption.iloc[0], 1., continuation, w.PROB)
    assert expected == pytest.approx(metrics["utility"])
    assert not np.isclose(expected, w.evaluate(Preferences(2., .04, 1., .5), ids)[0]["utility"])
    assert not np.isclose(expected, w.evaluate(Preferences(3., .04, 1., .75), ids)[0]["utility"])


def test_policies_precede_evaluation_and_obey_grid_bound():
    summary, t = w.welfare_study()
    _, other = w.welfare_study(test_seed=971)
    assert not summary["failures"]
    assert len(t["metrics"]) == 18 and t["metrics"].gap.max() <= 1e-10
    assert t["leaves"].terminal_surplus.min() > 0
    pd.testing.assert_frame_equal(t["policies"], other["policies"])
    np.testing.assert_array_equal(t["metrics"].equivalent, other["metrics"].equivalent)
    assert not t["metrics"].sampled_gap.equals(other["metrics"].sampled_gap)


@pytest.mark.parametrize("bad", [[1., 2., 3., 4., 5.], [0, 1], [77]*5, [-1]*5])
def test_invalid_policy_rejected(bad):
    with pytest.raises(ValueError):
        w.evaluate(Preferences(2., .04, 1.), bad)
