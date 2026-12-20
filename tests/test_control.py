from math import exp

import numpy as np
import pytest

from qfe_infra.control import Control, Interval, Limits, Market, simulate


MARKET = Market(.02, [.10, .05], [[.04, .01], [.01, .09]])
PATH = [Interval(.1, (10, 20), .4, (11, 18)), Interval(.7, (12, 17), 1., (13, 22))]


@pytest.mark.parametrize("withdrawal", [0, 7])
def test_fills_reconcile_and_only_observe_closes(withdrawal):
    observed = []

    def policy(state):
        observed.append(state)
        return Control((.4, .5) if state.time == 0 else (0., .6), withdrawal)

    ledger = simulate(MARKET, 100, (8, 21), PATH, policy)
    assert observed == [ledger[0].observed, ledger[0].close]
    assert observed[1].prices == (11, 18)
    wealth = 100
    for row, bar in zip(ledger, PATH):
        old = row.observed
        wealth += old.cash * (exp(.02 * (bar.open_time - old.time)) - 1)
        wealth += np.dot(old.shares, np.subtract(bar.opens, old.prices))
        assert row.before.wealth == pytest.approx(wealth)
        wealth -= withdrawal
        assert row.after.wealth == pytest.approx(wealth)
        w = np.array(row.requested.weights)
        assert row.close.shares == pytest.approx(wealth * w / bar.opens)
        wealth *= (1 - w.sum()) * exp(.02 * (bar.close_time - bar.open_time)) + w @ (
            np.array(bar.closes) / bar.opens)
        assert row.close.wealth == pytest.approx(wealth)


def test_gap_revalidates_withdrawal():
    with pytest.raises(ValueError, match="withdrawal"):
        simulate(MARKET, 100, (9, 18), PATH[:1] + [Interval(.5, (1, 1), .6, (2, 2))],
                 lambda s: Control((1., 0.), 50 if s.time else 0))


@pytest.mark.parametrize("action", [Control((.1,)), Control((0., -1.)), Control((.5, .6)),
                                    Control((np.nan, 0)), Control((0, 0), -1), Control((0, 0), 100)])
def test_reject_infeasible_actions(action):
    with pytest.raises(ValueError):
        simulate(MARKET, 100, (10, 10), PATH, lambda s: action)


def test_short_and_financing_require_separate_permissions():
    def run(limits):
        return simulate(MARKET, 100, (10, 10), PATH, lambda s: Control((1.3, -.2)), limits=limits)

    for limits in [Limits(2, True), Limits(2, borrow=True), Limits(1, True, True)]:
        with pytest.raises(ValueError):
            run(limits)
    assert run(Limits(2, True, True))[0].after.cash < 0


@pytest.mark.parametrize("interval", [Interval(0, (1, 1), 1, (1, 1)), Interval(.1, (0, 1), .2, (1, 1))])
def test_execution_requires_later_open_and_positive_prices(interval):
    with pytest.raises(ValueError):
        simulate(MARKET, 100, (1, 1), [interval], lambda s: Control((0, 1)))


@pytest.mark.parametrize("cov", [[[1, 1], [1, 1]], [[1, 2], [3, 1]], [[1]]])
def test_invalid_market(cov):
    with pytest.raises(ValueError):
        Market(.01, [.1, .2], cov)
