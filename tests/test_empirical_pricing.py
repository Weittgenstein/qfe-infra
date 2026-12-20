from dataclasses import replace
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")

from examples.empirical_pricing import main
from qfe_infra.asset_pricing.empirical import Design, paired_pricing, run_empirical, synthetic
from qfe_infra.asset_pricing.french import (
    ANNUAL, ARCHIVES, DAILY, MONTHLY, read_french, reconstruct, replication,
)


SHORT = Design(beta_window=12, price_window=12, release_gap=1, block=3, draws=40, seed=17)


def panels():
    rng = np.random.default_rng(17)
    dates = pd.date_range("1980-01-31", periods=96, freq=pd.offsets.MonthEnd(), tz="UTC")
    factors = pd.DataFrame(rng.normal(0, .02, (96, 2)), dates, ["Mkt-RF", "Size"])
    r = factors.to_numpy() @ rng.normal(size=(2, 12))+rng.normal(0, .01, (96, 12))
    r = pd.DataFrame(r, dates, [f"P{i}" for i in range(12)])
    return r.iloc[:, :7].copy(), r.iloc[:, 7:].copy(), factors


def test_known_risk_prices_and_maturity():
    data = synthetic()
    report = run_empirical(data, design=Design(draws=10))
    prices = report.tables["extended_forecast_prices"]
    expected = np.broadcast_to(list(data.source["truth"].values()), prices.shape)
    np.testing.assert_allclose(prices, expected, atol=1e-14, rtol=0)
    assert report.summary["rms_pricing_error"]["extended"] < 1e-14
    assert report.summary["rms_pricing_error"]["baseline"] > .001
    assert report.summary["return_rmse"]["extended"] > .02
    assert report.summary["attrition"]["matched_months"] == 180
    first = report.tables["calendar"].iloc[0]
    assert first.name == data.training.index[121]
    assert first.formation == data.training.index[120]
    assert first.latest_input == data.training.index[119]
    assert first.price_start == first.beta_start == data.training.index[60]
    actual = report.tables["forecasts"].actual.unstack()
    expected = data.test.sub(data.official.RF, axis=0).loc[actual.index, actual.columns]
    np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)


def test_independent_two_pass_and_paired_uncertainty():
    train, held, factors = panels()
    report = paired_pricing(train, held, factors, design=SHORT)
    first = 25

    def slopes(y, start):
        x = factors.iloc[start:start+12].to_numpy()
        centered = x-x.mean(axis=0)
        return np.linalg.solve(centered.T @ centered, centered.T @ y.iloc[start:start+12].to_numpy()).T

    def price(t):
        exposures = slopes(train, t-12)
        return np.linalg.solve(exposures.T @ exposures, exposures.T @ train.iloc[t].to_numpy())

    actual_prices = report.tables["extended_forecast_prices"]
    for i in (first, 46, len(train)-1):
        premia = np.mean([price(t) for t in range(i-13, i-1)], axis=0)
        day = held.index[i]
        np.testing.assert_allclose(actual_prices.loc[day], premia, atol=1e-13, rtol=0)
        predicted = report.tables["forecasts"].loc[day].extended
        np.testing.assert_allclose(predicted, slopes(held, i-13) @ premia, atol=1e-13, rtol=0)

    forecast = report.tables["forecasts"]
    screen = lambda label: (forecast.actual-forecast[label]).unstack().to_numpy()
    baseline, extended = screen("baseline"), screen("extended")
    rng = np.random.default_rng(SHORT.seed)
    changes = []
    for _ in range(SHORT.draws):
        ix = []
        while len(ix) < len(extended):
            start = rng.integers(len(extended))
            ix.extend((start+j) % len(extended) for j in range(SHORT.block))
        scores = [np.linalg.norm(panel[ix[:len(panel)]].mean(axis=0))/np.sqrt(panel.shape[1])
                  for panel in (extended, baseline)]
        changes.append(scores[0]-scores[1])
    result = report.summary["rms_pricing_error"]
    np.testing.assert_allclose([result["lower"], result["upper"]], np.quantile(changes, [.025, .975]))


def test_release_gap_later_returns_and_unseen_assets_do_not_leak():
    train, held, factors = panels()
    original = paired_pricing(train, held, factors, design=SHORT)
    revised = held.copy()
    revised.iloc[:, 0] += .4
    partial = paired_pricing(train, revised, factors, design=SHORT)
    for key in ("base_forecast_prices", "extended_forecast_prices"):
        pd.testing.assert_frame_equal(original.tables[key], partial.tables[key], check_exact=True)
    cutoff = train.index[50]
    train.iloc[49:] *= 2
    held.iloc[49:] += .3
    factors.iloc[49:] *= -1.1
    updated = paired_pricing(train, held, factors, design=SHORT)
    cols = ["baseline", "extended"]
    pd.testing.assert_frame_equal(original.tables["forecasts"].loc[:cutoff, cols],
                                  updated.tables["forecasts"].loc[:cutoff, cols], check_exact=True)
    assert not original.tables["forecasts"].loc[train.index[51], cols].equals(
        updated.tables["forecasts"].loc[train.index[51], cols])
    prefix = paired_pricing(train, held, factors, design=SHORT, as_of=cutoff)
    train.iloc[51:] = np.nan
    factors.iloc[51:] = np.inf
    held.iloc[51:] = np.inf
    again = paired_pricing(train, held, factors, design=SHORT, as_of=cutoff)
    assert prefix.summary == again.summary
    for name in prefix.tables:
        pd.testing.assert_frame_equal(prefix.tables[name], again.tables[name], check_exact=True)


def test_loss_calendar_handles_gaps_without_preselecting_future_data():
    train, held, factors = panels()
    held.iloc[40, 0] = np.nan
    report = paired_pricing(train, held, factors, design=SHORT)
    stats = report.summary["attrition"]
    assert stats["missing_test_returns"] == 1
    assert stats["incomplete_beta_rows"] == 12 and stats["missing_target_after_beta"] == 1
    assert stats["matched_months"] == 58 and stats["lost_to_common_dates"] == 52
    assert stats["candidate_rows"] == stats["matched_rows"]+52+12+1
    cal = report.tables["calendar"]
    assert cal.loc[held.index[40], "reason"] == "missing_target"
    assert cal.loc[held.index[41], "scored"]
    assert not cal.loc[held.index[42]:held.index[53], "scored"].any()
    assert cal.loc[held.index[54], "scored"]
    assert report.tables["forecasts"].loc[held.index[40], "extended"].notna().all()
    held.iloc[:, 0] = np.nan
    with pytest.raises(ValueError, match="matched"):
        paired_pricing(train, held, factors, design=SHORT)


def test_bad_dates_rank_data_or_design_are_rejected():
    train, held, f = panels()
    for kw in ({"block": 0}, {"draws": 1}, {"release_gap": -1}, {"beta_window": True}):
        with pytest.raises(ValueError):
            Design(**kw)
    with pytest.raises(ValueError, match="aligned"):
        paired_pricing(train, held.drop(held.index[50]), f, design=SHORT)
    with pytest.raises(ValueError, match="distinct"):
        paired_pricing(train, held.rename(columns={"P7": "P1"}), f, design=SHORT)
    with pytest.raises(ValueError, match="strict subset"):
        paired_pricing(train, held, f, baseline=list(f), design=SHORT)
    with pytest.raises(ValueError, match="Rank"):
        paired_pricing(train, held, f.assign(Size=f["Mkt-RF"]), design=SHORT)
    train.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        paired_pricing(train, held, f, design=SHORT)


def test_replication_checks_legs_and_handles_permutations():
    sample = synthetic(periods=48)
    legs = sample.legs
    factors = reconstruct(legs[legs.columns[::-1]])
    np.testing.assert_allclose(factors, sample.official[["SMB", "HML"]], atol=1e-15)
    annual = sample.annual_training.copy()
    annual.iloc[0, :2] += [.001, -.001]
    with pytest.raises(ValueError, match="Annual"):
        replication(replace(sample, annual_training=annual))
    official = sample.official.copy()
    official.iloc[0, 1] += .000052
    with pytest.raises(ValueError, match="Monthly factor"):
        replication(replace(sample, official=official))
    official.iloc[0, 1] -= .000002
    replication(replace(sample, official=official))
    sample.official.iloc[-1, -1] = np.nan
    with pytest.raises(ValueError, match="Missing RF"):
        run_empirical(sample, design=SHORT)


def write_archives(root, sample, *, mixed=False, daily=None):
    def text(table, form, digits):
        rendered = (table*100).to_csv(date_format=form, float_format=f"%.{digits}f")
        return rendered.replace("-99.9900,", "-99.99,")

    for key, filename in ARCHIVES.items():
        if key == "daily" and daily is None:
            continue
        stamp = "202509" if mixed and key == "test" else "202510"
        rows = [f"This file was created using the {stamp} CRSP database."]
        if key == "official":
            rows.append(text(sample.official, "%Y%m", 2))
        elif key == "daily":
            rows.extend([DAILY, text(daily, "%Y%m%d", 2)])
        else:
            data = getattr(sample, key)
            rows.extend([MONTHLY, text(data, "%Y%m", 4)])
            rows.extend(["Average Equal Weighted Returns -- Monthly", text(data*0, "%Y%m", 4)])
            if key == "training":
                rows.extend([ANNUAL, text(sample.annual_training, "%Y", 4)])
        with ZipFile(root/filename, "w") as handle:
            handle.writestr(filename.removesuffix("_CSV.zip")+".csv", "\n".join(rows))


def test_archive_round_trip_percent_rf_sentinels_and_offline_report(tmp_path, capsys):
    sample = synthetic(periods=96)
    sample.test.iloc[0, :2] = [-.9999, -9.99]
    write_archives(tmp_path, sample)
    loaded = read_french(tmp_path, start="2000-01", end="2007-12")
    assert loaded.test.isna().sum().sum() == 2
    assert loaded.source["vintage"] == "202510"
    np.testing.assert_allclose(loaded.training, sample.training, atol=5.01e-7)
    np.testing.assert_allclose(loaded.official, sample.official, atol=5.01e-5)
    report, _ = replication(loaded)
    assert report["annual"]["outside_rounding"] == 0
    args = ["--french", str(tmp_path), "--start", "2000-01", "--end", "2007-12",
            "--beta-window", "12", "--price-window", "12", "--block", "3", "--draws", "20",
            "--output-dir", str(tmp_path/"out")]
    main(args)
    file = Path(capsys.readouterr().out.strip())
    summary = json.loads(file.read_text())
    assert summary["source"] == loaded.source
    assert (file.parent/"pricing_errors.csv").exists()
    assert summary["attrition"]["missing_test_returns"] == 2
    with pytest.raises(ValueError, match="calendar"):
        read_french(tmp_path, start="1999-12", end="2007-12")
    write_archives(tmp_path, sample, mixed=True)
    with pytest.raises(ValueError, match="vintages"):
        read_french(tmp_path, start="2000-01", end="2007-12")


def test_daily_diagnostic_preserves_real_disagreements_without_changing_monthly_results(tmp_path):
    pytest.importorskip("exchange_calendars")
    from qfe_infra.datasets.calendar import expected_sessions
    sample = synthetic(periods=48)
    sessions = sorted(expected_sessions("XNYS", sample.legs.index[0].replace(day=1).date(),
                                        sample.legs.index[-1].date()))
    days = pd.DatetimeIndex(sessions, tz="UTC")
    daily = pd.DataFrame(0., index=days, columns=sample.legs.columns)
    last = daily.groupby(days+pd.offsets.MonthEnd(0)).tail(1).index
    daily.loc[last] = sample.legs.to_numpy()
    daily.iloc[0, 0] = .025
    write_archives(tmp_path, sample, daily=daily)
    data = read_french(tmp_path, start="2000-01", end="2003-12", daily=True)
    report = run_empirical(data, design=SHORT)
    assert report.summary["replication"]["daily_diagnostic"]["outside_rounding"] == 1
    control = run_empirical(replace(data, daily_legs=None), design=SHORT)
    assert report.summary["rms_pricing_error"] == control.summary["rms_pricing_error"]
    write_archives(tmp_path, sample, daily=daily.iloc[1:])
    with pytest.raises(ValueError, match="trading calendar"):
        read_french(tmp_path, start="2000-01", end="2003-12", daily=True)
