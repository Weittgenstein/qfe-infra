from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
pytest.importorskip("scipy")
pytest.importorskip("linearmodels")
pytest.importorskip("arch")

from qfe_infra.asset_pricing.conditional import (
    Design, Vintage, conditional_pricing, price_recovery, scaled_sdf, vintage_pricing,
)
from qfe_infra.asset_pricing.empirical import paired_pricing


D = Design(beta_window=18, price_window=13, block=5, draws=12, seed=7)


def sample():
    rng = np.random.default_rng(987)
    dates = pd.date_range("2000-01-31", periods=120, freq=pd.offsets.MonthEnd(), tz="UTC")
    f = rng.normal([.005, .002], [.02, .017], size=(120, 2))
    b = rng.normal(size=(15, 2))
    y = pd.DataFrame(f @ b.T + rng.normal(size=(120, 15))*.02,
                     dates, [f"a{i}" for i in range(15)])
    return y.iloc[:, :10], y.iloc[:, 10:], pd.DataFrame(f, dates, ["Mkt-RF", "HML"])


@pytest.mark.parametrize("gap", [0, 1, 3])
def test_forecast_against_separate_ols_and_existing_models(gap):
    r, y, f = sample()
    d = replace(D, release_gap=gap)
    old = paired_pricing(r, y, f, design=d)
    study = conditional_pricing(r, y, f, design=d, state_window=5)
    pred = study.tables["forecasts"]
    np.testing.assert_allclose(pred[["market", "constant"]], old.tables["forecasts"][["baseline", "extended"]])
    b, p, t = d.beta_window, d.price_window, 45
    stop = t-gap
    prices, states = [], []
    for u in range(stop-p, stop):
        design = np.column_stack([np.ones(b), f.iloc[u-b:u]])
        exposures = np.linalg.lstsq(design, r.iloc[u-b:u], rcond=None)[0][1:].T
        prices.append(np.linalg.pinv(exposures) @ r.iloc[u].to_numpy())
        states.append([1, f.iloc[u-gap-5:u-gap, 0].mean()])
    params = np.linalg.lstsq(states, prices, rcond=None)[0]
    expected = [1, f.iloc[stop-5:stop, 0].mean()] @ params
    beta = np.linalg.lstsq(np.column_stack([np.ones(b), f.iloc[stop-b:stop]]),
                           y.iloc[stop-b:stop], rcond=None)[0][1:].T
    np.testing.assert_allclose(pred.loc[f.index[t]].conditional, beta @ expected)
    np.testing.assert_allclose(study.tables["conditional_prices"].loc[f.index[t]], expected)
    np.testing.assert_allclose(study.tables["slope"].loc[f.index[t]], params[1])
    assert study.tables["calendar"].loc[f.index[t], "latest"] == f.index[stop-1]


def test_refit_rebuilds_raw_exposures_and_common_mask_on_jumps():
    r, y, f = sample()
    y = y.copy()
    y.iloc[52, 3] = np.nan
    study = conditional_pricing(r, y, f, design=D)
    rng = np.random.default_rng(D.seed)
    indices = (rng.integers(len(f), size=24)[:, None]+np.arange(5)).ravel() % len(f)
    sampled = [t.iloc[indices].set_axis(f.index) for t in (r, y, f)]
    expected = paired_pricing(*sampled, design=D)
    row = study.tables["refits"].iloc[0]
    assert row.constant_minus_market_pricing == pytest.approx(expected.summary["rms_pricing_error"]["change"])
    assert row.months == expected.summary["attrition"]["matched_months"]
    assert not study.tables["calendar"].loc[f.index[52], "scored"]
    assert study.tables["calendar"].loc[f.index[53], "scored"]
    assert not study.tables["calendar"].loc[f.index[54], "scored"]
    assert len(study.summary["changes"]) == 4
    assert study.summary["simultaneous_95_radius"] > 0
    assert np.linalg.eigvalsh(study.tables["price_covariance"]).min() > 0


def test_future_month_invariance_and_singular_design():
    r, y, f = sample()
    first = conditional_pricing(r, y, f, as_of=f.index[82], design=D)
    f.iloc[83:, :] = 0.
    second = conditional_pricing(r, y, f, as_of=f.index[82], design=D)
    assert first.summary == second.summary
    with pytest.raises(ValueError, match="Rank-deficient"):
        conditional_pricing(r, y, f, design=D)
    with pytest.raises(ValueError, match="windows"):
        conditional_pricing(r, y, f, design=D, state_window=18)


def test_vintage_receipt_first_scores_and_revised_inputs():
    r, y, f = sample()
    vintages = [Vintage(f.index[i+1], r.iloc[:i+1], y.iloc[:i+1], f.iloc[:i+1]) for i in range(30, 119)]
    cutoff = f.index[-1]
    result = vintage_pricing(vintages, as_of=cutoff, design=D)
    fixed = conditional_pricing(r, y, f, as_of=f.index[-2], design=D)
    pd.testing.assert_frame_equal(result.tables["forecasts"], fixed.tables["forecasts"], check_exact=False)
    changed = y.copy()
    changed.iloc[48] += .1
    revised = [replace(v, held=changed.loc[v.held.index]) if v.known >= f.index[55] else v
               for v in vintages]
    replacement = vintage_pricing(revised[::-1], as_of=cutoff, design=D)
    a, z = result.tables["forecasts"], replacement.tables["forecasts"]
    pd.testing.assert_series_equal(a.actual, z.actual)
    pd.testing.assert_frame_equal(a.loc[:f.index[55]], z.loc[:f.index[55]])
    assert not a.loc[f.index[56]].equals(z.loc[f.index[56]])
    assert replacement.tables["calendar"].loc[f.index[56], "fit_receipt"] == f.index[55]
    incomplete = vintage_pricing(vintages[5:], as_of=cutoff, design=D)
    assert incomplete.summary["missing_vintage"] == 5
    with pytest.raises(ValueError, match="Ambiguous"):
        vintage_pricing(vintages*2, as_of=cutoff, design=D)
    with pytest.raises(ValueError, match="future"):
        vintage_pricing([Vintage(f.index[80], r, y, f)], as_of=cutoff, design=D)
    with pytest.raises(ValueError, match="timezone"):
        vintage_pricing(vintages, as_of="2002-01-01", design=D)


def test_scaled_gmm_binds_training_state_and_discounted_excess():
    r, y, f = sample()
    split = f.index[78]
    result = scaled_sdf(r, y, f, split=split, state_window=6, lags=3)
    early = result.summary["scaled"]
    products = result.tables["scaled_products"]
    idx = f.index[80:]
    z = np.array([f.iloc[t-7:t-1, 0].mean() for t in range(7, len(f))])
    z = (z-z[:72].mean())/np.std(z[:72], ddof=1)
    x = np.column_stack([f.iloc[80:], (f.iloc[80:].T*z[-len(idx):]).T])
    m = 1-(x-np.array(list(early["factor_means"].values())))@np.array(list(early["params"].values()))
    np.testing.assert_allclose(products, m[:, None]*y.loc[idx].to_numpy())
    f.iloc[80:, 1] += .01
    y = y.copy()
    y.iloc[80] = np.nan
    after = scaled_sdf(r, y, f, split=split, state_window=6, lags=3).summary["scaled"]
    assert early["params"] == after["params"]
    assert after["test_months"] == early["test_months"]-1
    assert early["test_euler_rms"] != after["test_euler_rms"]


def test_measurement_error_recovery_is_seeded():
    frame = price_recovery(runs=2, draws=3)
    assert len(frame) == 6 and frame.width.gt(0).all()
    pd.testing.assert_frame_equal(frame, price_recovery(runs=2, draws=3))
