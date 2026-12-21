"""Synthetic calibration targets. No SCF files required."""
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
from qfe_infra.economics.us_households import _ratio_se, calibrate_us


def moments():
    return dict(income=100., networth=800., liquid=50., retirement=130., income_log_sd=.8,
                working_income=120., retired_income=90., median_networth=150.,
                median_liquid=7., p90_liquid=100., p90_networth=1350.)


def test_ratio_variance_preserves_numerator_denominator_dependence():
    u = dict(order=["liquid", "income"], covariance=[[4., .5], [.5, 1.]])
    se = _ratio_se(moments(), u, "liquid", "income")
    assert se == pytest.approx(np.sqrt(4+.25-.5)/100)
    u["covariance"][0][1] = 1.
    with pytest.raises(ValueError):
        _ratio_se(moments(), u, "liquid", "income")


def test_calibration_and_validation_moments_are_distinct():
    inputs = moments()
    fit = calibrate_us(inputs, periods=5)
    json.dumps(fit, allow_nan=False)
    a, h, life = (fit[k] for k in ("aiyagari", "hank", "lifecycle"))
    assert a["capital"]/a["parameters"]["wage"] == pytest.approx(8.)
    assert abs(a["diagnostics"]["asset_gap"]) < 1e-7
    assert h["parameters"]["rules"]["debt"] == 2.
    assert (1+h["parameters"]["rules"]["rate"])**4 == pytest.approx(1.01)
    assert h["diagnostics"]["local_agreement"]
    assert abs(h["diagnostics"]["nonlinear"]["asset_error"]) < 1e-8
    assert life["diagnostics"]["survival_to_65"] == pytest.approx((77402+86231)/(97963+98811))
    assert life["targets"]["retired_over_working_income"] == .75
    assert life["profile"]["saving"][-1] == 0
    # Changing a validation-only quantile must never shift prices or choices.
    changed = calibrate_us(dict(inputs, median_liquid=12., median_networth=120.), periods=5)
    for name in fit:
        assert fit[name]["validation"] != changed[name]["validation"]
        for key in set(fit[name])-{"validation"}:
            assert fit[name][key] == changed[name][key]


@pytest.mark.parametrize("override", [
    dict(income=0), dict(liquid=-1), dict(retirement=np.nan), dict(median_networth=None),
])
def test_reject_invalid_calibration_target(override):
    with pytest.raises(ValueError):
        calibrate_us(moments() | override)
