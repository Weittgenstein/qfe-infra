from copy import deepcopy
import shutil

import numpy as np
import pandas as pd
import pytest

from examples import macro_finance as cli, public_surveys
from qfe_infra.economics import macro_finance as model, survey_exposure
from qfe_infra.economics.julia_bridge import DEPOT


@pytest.fixture(scope="module")
def solved():
    if not shutil.which("julia") or not (DEPOT / "packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    return model.benchmark("macro_finance", "test", model.calibration(), model.verify)


def test_closed_form_marginal_propensities():
    p = model.calibration()
    # In the riskless one-active-bond limit dc/dcash = 1/(1+beta).
    # With zero savings and both lower bounds binding the propensity is one.
    p.update(income_risk=0., beta=[.95, .90], young=[.8, .2], old=[.2, .6])
    bond = (.95*.7-.2/p["gross"])/1.95
    rows = [[1, 1, bond, 0, .7-bond, *([.2+p["gross"]*bond]*4)], [1, 2, 0, 0, .1, *([.6]*4)]]
    np.testing.assert_allclose(-model._derivatives(p, rows, .1)[:, 0, 2], [1/1.95, 1.])


def test_matched_shocks_policy_feedback_and_cohort_accounting(solved):
    report, result = solved
    p, checks = report["parameters"], report["diagnostics"]
    assert {"macro_finance.jl", "hank.jl", "hank.py"} <= report["source_sha256"].keys()
    assert max(checks["max_residuals"].values()) < 1e-10
    assert max(checks["derivative_error"].values()) < 1e-7
    tables = model._tables(p, result, checks)
    paths, households = tables["paths"], tables["households"]
    assert len(paths) == 3*5*12 and len(households) == len(paths)*8
    assert not paths.isna().any().any() and not households.isna().any().any()
    assert paths.groupby(level=["scenario", "period"]).shock.nunique().eq(1).all()
    steady = paths.xs("steady", level="scenario")
    np.testing.assert_allclose(steady.consumption, .9)
    np.testing.assert_allclose(paths.settlement, 0, atol=1e-16)
    groups = households.groupby(level=["design", "scenario", "period"])
    np.testing.assert_allclose(groups.young.mean()+groups.retired.mean(), paths.consumption)
    assert paths.loc["fixed"].gross_receipts.eq(0).all()
    assert paths.loc["fixed"].consumption_vs_fixed.eq(0).all()
    for scenario, sign in (("tightening", 1), ("easing", -1)):
        impact = paths.xs((scenario, 1), level=("scenario", "period"))
        assert sign*impact.at["reset", "first_order_direct"] < 0
        assert sign*impact.at["reverse", "first_order_direct"] > 0
        assert sign*impact.at["reset", "consumption_vs_fixed"] < 0
        assert sign*impact.at["reverse", "consumption_vs_fixed"] > 0
        assert impact.at["fixed", "consumption"] == pytest.approx(
            impact.at["reset", "consumption"]-impact.at["reset", "consumption_vs_fixed"])
        low = households.at[("reset", scenario, 1, 1), "settlement"]
        high = households.at[("reset", scenario, 1, 8), "settlement"]
        assert low == -high and sign*low < 0
    np.testing.assert_allclose(paths.purchase_price+paths.resale, 0., atol=1e-12)
    np.testing.assert_allclose(paths.fiscal+paths.real_return, 0., atol=1e-12)


@pytest.mark.parametrize("field,column,message", [
    ("ledger", 1, "exposure keys"), ("ledger", 2, "ledger"), ("ledger", 3, "ledger"),
    ("ledger", 4, "ledger"), ("ledger", 5, "ledger"), ("path", 1, "shock"),
    ("agents", 4, "budget"), ("agents", 8, "budget")])
def test_no_cancellation_of_corrupt_exposures(solved, field, column, message):
    report, result = solved
    bad = deepcopy(result)
    table = bad["paths"][6][field]
    table[0][column] += .001
    table[1][column] -= .001
    with pytest.raises(ValueError, match=message):
        model.verify(report["parameters"], bad)


def test_no_missing_or_swapped_scenario(solved):
    report, result = solved
    bad = deepcopy(result)
    bad["paths"].reverse()
    with pytest.raises(ValueError, match="scenario"):
        model.verify(report["parameters"], bad)
    bad["paths"].pop()
    with pytest.raises(ValueError, match="Missing"):
        model.verify(report["parameters"], bad)


def test_survey_receives_impact_prices_only(tmp_path, monkeypatch):
    def read(root, name, cutoff):
        assert root == tmp_path and name == public_surveys.SCF
        assert cutoff == pd.Timestamp("2026-12-15T06:00Z")
        from contextlib import nullcontext
        return {}, nullcontext()

    def price(archive, *, rate_change, equity_return):
        values = dict(interest=rate_change, revaluation=equity_return)
        table = pd.DataFrame([values], index=["all"])
        return values, dict(wealth=table, implicates=table)

    monkeypatch.setattr(public_surveys, "read", read)
    monkeypatch.setattr(survey_exposure, "survey_exposure", price)
    powers = {"fixed": dict(rate_change=.01, equity_return=-.04, consumption_change=-1.),
              "reset": dict(rate_change=.02, equity_return=-.03, consumption_change=-2.)}
    report, tables = dict(source_sha256={}, diagnostics=dict(tightening=powers)), {}
    cli.survey(report, tables, tmp_path, "2026-12-15T06:00Z")
    assert report["survey"]["designs"]["reset"] == dict(interest=.02, revaluation=-.03)
    assert tables["scf_wealth"].loc[("fixed", "all"), "interest"] == .01
    assert "consumption_change" not in tables["scf_wealth"].columns
