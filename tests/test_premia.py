from dataclasses import replace
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")
from qfe_infra.joint.premia import realized_variance, term_premium, variance_premium
from qfe_infra.joint.study import CUTOFF, premia_study, rate_inputs, variance_inputs


def test_strip_convergence_and_matched_log_contract():
    errors = []
    for n in (101, 201, 401):
        curve, args = variance_inputs(n)
        v, selected = variance_premium(curve, **args)
        errors.append(abs(v.risk_neutral-.22**2))
        assert len(selected) == n+1
    assert errors[-1] < 1e-5 and min(np.array(errors[:-1])/errors[1:]) > 3.9
    gross = np.exp(-.03/365)*np.exp(np.diff(np.log([r.value for r in args["spots"]])))
    pay = 2*(gross-1-np.log(gross))
    assert v.physical == pytest.approx(365*pay[:180].mean())
    assert v.physical_se == pytest.approx(365*pay[:180].std(ddof=1)/np.sqrt(180))
    rv = realized_variance(v, args["spots"], as_of=CUTOFF+timedelta(days=30))
    assert rv == pytest.approx(365*pay[180:].mean())
    assert v.premium == pytest.approx(v.risk_neutral-v.physical)


def test_variance_future_revision_and_settlement_gate():
    curve, args = variance_inputs()
    before, _ = variance_premium(curve, **args)
    late = CUTOFF+timedelta(hours=1)
    args["quotes"].append(replace(args["quotes"][0], premium=99., published_at=late, revision="late"))
    args["spots"].append(replace(args["spots"][180], value=90, available=late, revision="new"))
    args["spots"][-2] = replace(args["spots"][-2], value=150)
    assert variance_premium(curve, **args)[0] == before
    with pytest.raises(ValueError, match="matured"):
        realized_variance(before, args["spots"], as_of=CUTOFF+timedelta(days=29))
    with pytest.raises(ValueError):
        realized_variance(before, args["spots"][:-2], as_of=CUTOFF+timedelta(days=30))
    # A revision to the initial fixing cannot change the locked contract.
    maturity = CUTOFF+timedelta(days=30)
    assert realized_variance(before, args["spots"], as_of=maturity) == realized_variance(
        before, args["spots"][:-1], as_of=maturity)


@pytest.mark.parametrize("case", ["calendar", "support", "static", "symbol", "missing", "units", "gap"])
def test_fail_closed(case):
    curve, args = variance_inputs()
    if case == "calendar":
        args["calendar"] = args["calendar"][::-1]
    elif case == "support":
        args["quotes"] = args["quotes"][199:202]
    elif case == "static":
        args["quotes"][110] = replace(args["quotes"][110], premium=1000.)
    elif case == "symbol":
        args["quotes"][0] = replace(args["quotes"][0], symbol="OTHER")
    elif case == "missing":
        del args["spots"][20]
    elif case == "units":
        args["spots"][20] = replace(args["spots"][20], unit="index")
    else:
        args["calendar"] = np.delete(args["calendar"], -2)
    with pytest.raises(ValueError):
        variance_premium(curve, **args)


def test_term_convexity_independent_covariance_and_revisions():
    curve, rows = rate_inputs()
    report, path, training = term_premium(curve, rows)
    assert path.physical.iloc[1] == pytest.approx(rows[-1].value)
    x = training.short.to_numpy()
    design = np.column_stack([np.ones(60), x[:-1], training.activity.iloc[:-1]])
    a, b, c = np.linalg.lstsq(design, x[1:], rcond=None)[0]
    assert b == pytest.approx(report["coefficients"]["short"])
    sd = np.linalg.norm(x[1:]-design@[a, b, c])/np.sqrt(57)
    for n in range(1, 13):
        variance = sd**2*sum(((1-b**k)/(1-b))**2 for k in range(1, n))
        assert path.convexity.iloc[n-1] == pytest.approx(.5*variance*30/365/n)
        assert path.mean_rate_sd.iloc[n-1] == pytest.approx(np.sqrt(variance)/n)
    np.testing.assert_allclose(path.fitted, curve.factors[1:], atol=1e-13, rtol=0)
    np.testing.assert_allclose(path.term_premium, path.yield_cc-path.physical.expanding().mean())
    later = [replace(rows[3], available=CUTOFF, value=1000., revision="late"),
             replace(rows[-1], available=CUTOFF+timedelta(days=1), value=10., revision="late")]
    new, updated, _ = term_premium(curve, rows+later)
    assert report == new
    pd.testing.assert_frame_equal(updated, path)


@pytest.mark.parametrize("case", ["survey", "first", "macro", "history"])
def test_term_reject_unavailable_resets(case):
    curve, rows = rate_inputs()
    if case == "survey":
        rows.pop()
    elif case == "first":
        rows[-3] = replace(rows[-3], value=.4)
    elif case == "macro":
        rows[3] = replace(rows[3], release=CUTOFF)
    else:
        rows.pop(0)
    with pytest.raises(ValueError):
        term_premium(curve, rows)


def test_study_records_quotes_and_training():
    summary, tables = premia_study()
    assert summary["kind"] == "synthetic"
    assert len(tables["options"]) == 402 and len(tables["training"]) == 61
