from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from qfe_infra.datasets.macro import Observation
from qfe_infra.economics import filter_factor, replay_nowcast


def test_factor_matches_gaussian_conditioning_with_gaps():
    months = pd.period_range("2020-01", periods=5, freq="M")
    x = pd.DataFrame([[1, 2], [np.nan, np.nan], [-2, np.nan], [np.nan, 2], [1, 10]], index=months)
    state = filter_factor(x, persistence=.7)
    np.testing.assert_array_equal(state.observed, [2, 0, 1, 1, 2])
    for t in range(len(x)):
        i, j = np.where(x.iloc[:t+1].notna())
        cov = .7 ** np.abs(i[:, None] - i) + np.eye(len(i))
        cross = .7 ** (t - i)
        weights = np.linalg.solve(cov, cross)
        assert state.factor.iloc[t] == pytest.approx(weights @ x.to_numpy()[i, j])
        assert state.variance.iloc[t] == pytest.approx(1 - weights @ cross)
    pd.testing.assert_frame_equal(state.iloc[:4], filter_factor(x.iloc[:4], persistence=.7))
    for bad in (x.iloc[[0, 2]], x.iloc[::-1], x.fillna(np.inf)):
        with pytest.raises(ValueError):
            filter_factor(bad)


def history():
    def obs(name, period, value, lag):
        available = (period + 1).start_time.tz_localize("UTC") + pd.Timedelta(days=lag)
        return Observation(name, period.start_time.date(), value, "unit", None, available,
                           "2023-01-01T00:00Z", "original", "fixture")

    rows = []
    months = pd.period_range("2019-12", "2021-03", freq="M")
    for i, month in enumerate(months):
        rows.append(obs("A", month, 100 + i**2, 5))
        rows.append(obs("B", month, 50 + i + np.sin(i), 10))
    for i, quarter in enumerate(pd.period_range("2020Q1", periods=5, freq="Q")):
        rows.append(obs("Y", quarter, i**2, 20))
    return rows


def replay(rows, cutoff="2021-06-01T00:00Z", **kwargs):
    return replay_nowcast(rows, monthly=("A", "B"), target="Y", first_quarter="2020Q1",
                          last_quarter="2021Q1", min_train=3, as_of=cutoff, **kwargs)


def test_quarterly_bridge_reference_and_matched_vintages():
    rows = history()
    run = replay(rows, persistence=0)
    f = run.forecasts
    assert set(f.quarter.astype(str)) == {"2020Q4", "2021Q1"}
    assert list(f.measurements[:3]) == [0, 1, 2]
    assert (f.last_label_at <= f.as_of).all() and (f.train_through < f.quarter).all()
    assert "actual" not in f and (run.scores.as_of < run.scores.known).all()
    assert list(run.scores.as_of) == list(f.as_of)
    np.testing.assert_allclose(run.scores.error, f.forecast - run.scores.actual)
    np.testing.assert_allclose(f.delta, f.groupby("quarter").forecast.diff(), equal_nan=True)
    assert f.baseline.iloc[0] == pytest.approx(5 / 3)
    # At zero persistence each fully measured posterior mean is (z1+z2)/3.
    levels = np.array([[r.value for r in rows if r.series == s] for s in ("A", "B")])
    growth = np.diff(np.log(levels))
    z = (growth - growth[:, :12].mean(1)[:, None]) / growth[:, :12].std(1, ddof=1)[:, None]
    q = (z.sum(0) / 3).reshape(-1, 3).mean(1)
    slope, intercept = np.polyfit(q[:4], [0, 1, 4, 9], 1)
    assert f.iloc[-1].forecast == pytest.approx(slope*q[-1] + intercept)
    assert f.iloc[-1].prob_below_mean < .5 and f.iloc[-1].regime == "strong"


def test_prefix_revisions_missing_expiry_and_simultaneous_news():
    rows = history()
    delayed = "2021-02-17T20:00Z"
    rows += [replace(rows[20], value=2000, available="2021-02-12T00:00Z",
                     release=delayed, revision="new", valid_until="2021-03-01T00:00Z"),
             replace(rows[21], value=None, available=delayed, revision="withdrawn"),
             replace(rows[-2], value=-500, available=delayed, revision="changed")]
    full = replay(rows[::-1])
    stamp = pd.Timestamp(delayed)
    cutoff = stamp - pd.Timedelta(seconds=1)
    prefix = replay(rows[:-3], cutoff)
    assert (full.changes.as_of == stamp).sum() == 3
    assert (full.changes.action == "expired").sum() == 1
    assert (full.forecasts.as_of == stamp).sum() == 1
    assert full.forecasts.loc[full.forecasts.as_of == stamp, "delta"].item() != 0
    pd.testing.assert_frame_equal(prefix.forecasts, full.forecasts.loc[full.forecasts.as_of <= cutoff])
    pd.testing.assert_frame_equal(prefix.changes, full.changes.loc[full.changes.as_of <= cutoff],
                                  check_dtype=False)
    assert (full.scores.revision == "original").all()
    assert full.forecasts.loc[full.forecasts.as_of == stamp, "baseline"].item() == 3.5
    # With both October indicators gone, 2020Q4 drops from both fits.
    assert full.forecasts.baseline.iloc[-1] == pytest.approx(5 / 3)
    assert len(prefix.forecasts) > len(prefix.scores)
    future = replay(rows[:-4] + [replace(rows[-4], value=1e5)] + rows[-3:])
    pd.testing.assert_frame_equal(full.forecasts, future.forecasts)
    assert future.scores.actual.iloc[-1] != full.scores.actual.iloc[-1]


def test_nowcast_guards():
    rows = history()
    for bad in (dict(unit="percent"), dict(series="other"), dict(value=0),
                dict(available="2019-11-03T01:00Z"), {}):
        with pytest.raises(ValueError):
            replay(rows + [replace(rows[0], **bad)])
    with pytest.raises(ValueError):
        replay(rows, "2021-04-01")
    with pytest.raises(ValueError):
        replay(rows, persistence=1.)
    assert replay(rows, "2020-06-01T00:00Z").forecasts.empty


def test_training_ledger_reconstructs_both_predictions_and_excludes_new_information():
    rows = history()
    later = replace(rows[15], value=201, revision="changed", available="2021-03-07T15:00Z")
    run = replay([*rows, later])
    ledger = run.training
    assert (ledger.known <= ledger.as_of).all()
    assert (ledger.train_quarter < ledger.quarter).all()
    assert not ledger.duplicated(["as_of", "train_quarter"]).any()
    pd.testing.assert_frame_equal(replay(rows, "2021-03-07T14:59Z").training,
                                  ledger.loc[ledger.as_of < later.known])
    for item in run.forecasts.itertuples():
        sample = ledger.loc[ledger.as_of == item.as_of]
        assert len(sample) == item.n_train
        assert sample.value.mean() == pytest.approx(item.baseline)
        slope, constant = np.polyfit(sample.signal, sample.value, 1)
        assert constant + slope*item.signal == pytest.approx(item.forecast)
