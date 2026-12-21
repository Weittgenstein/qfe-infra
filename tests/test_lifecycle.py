from itertools import product

import numpy as np
import pytest

pytest.importorskip("scipy")
from qfe_infra.economics.heterogeneous import Income, Savings, rouwenhorst
from qfe_infra.economics.lifecycle import solve_lifecycle


def test_two_age_all_actions_against_exhaustive_expected_log_utility():
    pref = Savings(points=71, ceiling=3., gamma=1)
    life = solve_lifecycle(Income([1], [[1]]), pref, earnings=[2., .1],
                           retirement=1, survival=[.9, 0.], rate=0.,
                           excess=[-.4, .6], shares=[0., .25, .5, .75, 1.])
    grid = pref.grid
    for i, cash in enumerate(grid+2):
        alternatives = []
        for saving, x in product(grid, np.linspace(0, 1, 5)):
            states = [saving*(1+x*r) for r in (-.4, .6)]
            if saving < cash and max(states) <= grid[-1]:
                value = np.log(cash-saving)+pref.beta*.9*np.mean(np.interp(states, grid, np.log(grid+.1)))
                alternatives.append((value, saving, x))
        best = max(alternatives)
        assert life.value[0, i, 0] == pytest.approx(best[0])
        assert life.saving[0, i, 0] == best[1]
        assert life.risky_share[0, i, 0] == best[2]
    assert 0 < life.risky_share[0, 0, 0] < 1
    assert life.expected_estate[0] == pytest.approx(.1*(life.mean(life.consumption)[1]-.1))


def test_cohort_accounts_and_terminal_consumption():
    labor = rouwenhorst(4)
    life = solve_lifecycle(labor, Savings(points=51), earnings=[1., 1., .7, .7],
                           retirement=2, survival=[.97, .95, .91, 0.])
    np.testing.assert_allclose(life.conditional_mass.sum(axis=(1, 2)), 1.)
    np.testing.assert_allclose(life.survival_to_age, [1., .97, .97*.95, .97*.95*.91])
    np.testing.assert_allclose(life.mean(life.consumption+life.saving),
                               life.conditional_mass.sum(axis=2) @ life.grid + [1., 1., .7, .7])
    assert life.saving[-1].max() == life.expected_estate[-1] == 0.


@pytest.mark.parametrize("invalid", [
    dict(earnings=[1, -1]), dict(retirement=2), dict(survival=[1, .1]),
    dict(excess=[-1.1, .2]), dict(probability=[.3, .6]), dict(shares=[1,0]),
])
def test_bad_lifecycle(invalid):
    with pytest.raises(ValueError):
        solve_lifecycle(rouwenhorst(), Savings(),
                        **(dict(earnings=[1., 1.], retirement=1, survival=[.9, 0.]) | invalid))
