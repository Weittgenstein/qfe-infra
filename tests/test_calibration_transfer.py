"""Independent checks for counterfactual order effects and CE24 clearing."""
from dataclasses import replace
from itertools import permutations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
from examples.calibration_transfer import AS_OF, study, synthetic_parent
from qfe_infra.economics import editions
from qfe_infra.economics.calibration_transfer import (
    Change, balance_targets, decompose, transfer_hank,
)


def test_order_average_agrees_with_explicit_permutations():
    groups = ("debt", "pension", "releases", "income")
    calls = []

    def response(s):
        x, y, z, t = [float(k in s) for k in groups]
        return 1 + x - 2*x*y + y*z + 3*t*x*z

    def solve(s):
        calls.append(s)
        return response(s)

    result = decompose(groups, solve)
    assert len(calls) == len(set(calls)) == 2**len(groups)
    effects = {k: [] for k in groups}
    for order in permutations(groups):
        for i, name in enumerate(order):
            effects[name].append(response(order[:i+1]) - response(order[:i]))
    for name, values in effects.items():
        assert result["shapley"][name] == pytest.approx(np.mean(values))
        assert result["ranges"][name] == [min(values), max(values)]
        assert result["forward"][name] == values[0]
    assert result["interaction"] == 2
    assert result["joint"] == 3
    assert result["residual"] < 1e-12
    assert decompose(tuple(reversed(groups)), response)["forward"] == result["reverse"]
    with pytest.raises(ValueError):
        decompose(groups, lambda _: np.nan)
    for invalid in (["a", "a"], [], ["x"]*9, "name", set(groups)):
        with pytest.raises(ValueError):
            decompose(invalid, response)


def test_balance_wave_local_keys_and_ratio_of_totals():
    frame = pd.DataFrame(dict(wave=[1, 2, 2], household=[1, 1, 2], weight=[1., 2., 1.],
                              annual_income=[10., 50., 100.], liquid=[20., 25., 15.],
                              locked=[40., 10., 20.]))

    def select(data):
        return balance_targets(data, wave=2, source="local wave", available_at=AS_OF)

    changes = select(frame)
    assert set(changes) == {"debt", "pension"}
    assert changes["debt"].value == 4*65/200
    assert changes["pension"].value == 4*40/200
    assert select(frame[1:]) == changes
    for bad in (frame.assign(weight=0.), frame.assign(household=1),
                frame.assign(locked=-1.), frame.assign(annual_income=0.),
                frame.assign(wave=1), frame.assign(liquid=np.inf)):
        with pytest.raises(ValueError):
            select(bad)


@pytest.fixture(scope="module")
def base():
    return synthetic_parent()


def test_transfer_reclears_each_subset_and_preserves_provenance(base, tmp_path):
    record = study(base, base.digest)
    restored = editions.load(tmp_path/"bridge", digest=record.save(tmp_path/"bridge"), as_of=AS_OF)
    assert restored == record
    assert record.level == 3 and record.sources["parent"] == base.digest
    assert record.parameters["origins"]["pension"]["kind"] == "calibrated"
    assert record.parameters["origins"]["payout"]["kind"] == "assumed"
    assert record.parameters["origins"]["beta"]["kind"] == "equilibrium"
    assert record.parameters["origins"]["annual_persistence"]["kind"] == "inherited"
    fixed = record.diagnostics["fixed_beta"]
    assert abs(fixed["excess_assets"]) > .1
    assert fixed["excess_goods"] == pytest.approx(fixed["excess_assets"]*.005, abs=1e-9)
    assert record.parameters["beta"] > fixed["beta"]
    rows = record.results["coalitions"]
    assert len(rows) == 8
    for row in rows:
        assert max(map(abs, row["clearing"].values())) < 1e-8
        assert row["nonlinear"]["goods_error"] < 1e-8
    effects = record.results["attribution"]
    # Directly subtract the two endpoint responses. Validate efficiency for
    # each allocation and distinguish order sensitivity from a coding error.
    for method in ("forward", "reverse", "shapley"):
        assert sum(effects[method].values()) == pytest.approx(rows[-1]["impact"]-rows[0]["impact"],
                                                               abs=1e-12)
    assert effects["forward"]["debt"] > 0 > effects["reverse"]["debt"]


def test_source_clock_parent_pin_and_unknown_inputs(base):
    c = Change(.15, "assumed", "policy", "study", "output coefficient", AS_OF)
    settings = dict(digest=base.digest, as_of=AS_OF, country="ZZ",
                    name="study", sample="synthetic", version="1")
    for changes, overrides in [({"beta": c}, {}), ({"rate": c}, {}), ({"phi_y": c}, dict(digest="x")),
                               ({"phi_y": replace(c, available_at="2030-02-01T00:00Z")}, {})]:
        with pytest.raises(ValueError):
            transfer_hank(base, changes, [.001], **(settings | overrides))
    with pytest.raises(ValueError):
        replace(c, source="")
    with pytest.raises(ValueError):
        replace(c, kind="estimated or assumed")
