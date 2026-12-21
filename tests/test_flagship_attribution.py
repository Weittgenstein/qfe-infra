"""Counterfactual order, delivery, accounting and downstream portfolio effects."""

from dataclasses import replace
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from examples.monetary_policy_to_execution import attribution, builders, generate, run
from examples.monetary_policy_to_execution.experiments import summarize
from examples.monetary_policy_to_execution.providers import records
from examples.monetary_policy_to_execution.schema import calendar
from qfe_infra.economics import reference
from qfe_infra.economics.julia_bridge import DEPOT
from qfe_infra.integration import observe


@pytest.fixture(scope="module")
def public(tmp_path_factory):
    directory = tmp_path_factory.mktemp("attribution") / "releases"
    generate.export(directory, 36, seed=3401)
    return tuple(records(directory / "public.jsonl"))


def test_default_stock_study_regression(public):
    result = summarize(run.study(public))
    assert result["score_dates"] == 24 and result["decisions"] == 35
    assert (result["nav_cents"], result["fees_cents"], result["fills"]) == (14452162, 19151, 347)
    assert round(result["cfo_mae_usd"]) == 1064907
    assert round(result["quarterly_ce"] * 10_000, 2) == 79.50


def test_choice_set_substitution_and_retention():
    costs = np.array([7_000, 12_000, 15_100])
    income, shifts = np.array([50_000]), np.array([0.01])
    before, old = attribution._choices(costs, income, shifts, budget=False, preference=False)
    after, new = attribution._choices(costs, income, shifts, budget=True, preference=False)
    assert old.tolist() == [[True, True, False]]
    assert new.tolist() == [[True, True, True]]
    assert before[2] == 0 < after[2]
    assert np.all(after[:2] < before[:2])
    assert before.sum() < after.sum() < 100
    assert after[0] / after[1] == pytest.approx(before[0] / before[1])


def test_control_and_continuation_use_only_issued_positions(public):
    control, _, issued, _ = attribution._run(public, None, 3, 0.35, 18)
    assert control == run.study(public, quarters=3, dynamic=True, protection="optimal", rule="optimal")
    f, filing = issued[0]
    projection = attribution._carry(f, filing, 18)
    changed = [
        replace(x, value=x.value + 1)
        if x.known_at > f.origin and x.name in ("orders", "backlog") else x
        for x in public
    ]
    info = observe(changed, as_of=f.origin)
    future = builders.forecasts(info, pd.Timestamp("2014-12-31", tz="UTC"), dynamic=True)
    assert attribution._carry(*future[f.symbol], 18) == projection
    assert projection[0]["end"] == "2015-06-30"
    assert projection[1]["end"] == "2015-09-30"
    with pytest.raises(ValueError, match="complete matched"):
        attribution._run([x for x in public if x.source != "BAY-1"], None, 3, 0.35, 18)


@pytest.fixture(scope="module")
def hank():
    if not shutil.which("julia") or not (DEPOT / "packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required to regenerate the solved eight-type model")
    return reference.solve("hank")


def test_late_shock_cannot_enter_prior_view(public, hank):
    end = pd.Timestamp("2019-09-30", tz="UTC")
    close = calendar(end)[1]
    delayed = [replace(x, available_at=close + pd.Timedelta(minutes=1))
               if x.source == "rates-19" and x.name == "shock" else x for x in public]
    info = observe(delayed, as_of=close)
    batch = builders.forecasts(info, end, dynamic=True, model=hank)
    trace = attribution.exposure(info, end, batch, hank)
    assert all(r["shock_source"] == "rates-18" and r["fresh_only"] == r["orders"][0] for r in trace)


@pytest.fixture(scope="module")
def design(public, hank):
    return json.loads(json.dumps(attribution.attribute(public, hank), allow_nan=False))


def test_impact_mapping_and_default_regression(design):
    assert design["counts"] == dict(exposed=189, changed_buyers=189, changed_choice_sets=1,
                                    changed_orders=3, distinct_shocks=1, eligibility_only=3,
                                    utility_only=1, fresh_only=1, unblended=6)
    assert len(design["mapping"]) == 210
    for r in design["mapping"]:
        assert r["eligibility_effect"] + r["utility_effect"] == pytest.approx(
            r["buyers"][1] - r["buyers"][0], abs=1e-12
        )
        if not r["shock_bp"]:
            assert len(set(r["orders"])) == 1
    moved = [r for r in design["mapping"] if r["orders"][0] != r["orders"][-1]]
    assert all(r["shock_source"] == "rates-19" and r["impulse"] == -0.00125 for r in moved)
    assert [r["changed_types"] for r in moved] == [[], [], [3]]
    assert moved[1]["eligibility_effect"] < 0 < moved[2]["eligibility_effect"]
    case = design["cases"]["published"]
    assert case["grid"] == case["hank"] == dict(nav_cents=13965858, decisions=35, fills=288, fees_cents=20965)
    assert case["identical_events"] and case["identical_return_scores"] and case["identical_balances"]
    assert case["changed_cfo_scores"] == case["changed_valuations"] == case["changed_return_panels"] == 0
    assert [(r["symbol"], r["orders"], r["eligible"], r["deliveries"], r["backlog"])
            for r in case["changed"]] == [
        ("BAY", [17, 18], [17, 17], [17, 17], [11, 12]),
        ("ASH", [19, 18], [19, 18], [18, 18], [13, 12]),
        ("CEDAR", [17, 18], [20, 20], [18, 18], [13, 14]),
    ]


def test_backlog_and_delivery_constraints_are_distinct(design):
    cases = design["cases"]
    bay, ash, cedar = cases["published"]["changed"]
    for row, delta in ((bay, 1), (ash, -1), (cedar, 0)):
        left, right = row["carry"]["capped"]
        assert right[0]["deliveries"] - left[0]["deliveries"] == delta
        assert left[1]["backlog"] == right[1]["backlog"]
    left, right = cedar["carry"]["capped"]
    assert right[0]["backlog"] - left[0]["backlog"] == 1
    assert right[1]["deliveries"] - left[1]["deliveries"] == 1
    assert right[1]["cfo_usd"] - left[1]["cfo_usd"] == 110546
    assert [path[0]["deliveries"] for path in cedar["carry"]["uncapped"]] == [18, 19]
    uncapped = cases["uncapped"]
    assert uncapped["changed"][1]["deliveries"] == [19, 18]
    assert uncapped["changed"][1]["cfo_usd"] == [1665594, 1614098]
    assert cases["immediate"]["identical_events"]
    fast = cases["immediate_uncapped"]
    assert fast["changed"][2]["deliveries"] == [31, 32]
    for row in fast["changed"][:2]:
        assert row["deliveries"] == [row["physical_ceiling"]] * 2
    for case, count, difference in ((uncapped, 1, 66461), (fast, 5, -763)):
        assert case["changed_revisions"] == case["changed_cfo_scores"] == 1
        assert case["changed_valuations"] == 0
        assert case["changed_return_panels"] == 12
        assert case["changed_targets"] == count
        assert case["first_changed_panel"] < case["first_changed_target"]
        assert case["hank"]["nav_cents"] - case["grid"]["nav_cents"] == difference
