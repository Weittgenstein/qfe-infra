import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")
pytest.importorskip("linearmodels")
from qfe_infra.asset_pricing.kernels import compare_kernels
from qfe_infra.economics.julia_bridge import DEPOT
from qfe_infra.economics import pricing_study


def inputs():
    dates = pd.date_range("2010", periods=80, tz="UTC")
    rng = np.random.default_rng(777)
    f = pd.DataFrame({"benchmark": rng.normal(.01, .03, len(dates))}, index=dates)
    r = pd.DataFrame(rng.normal(0, .03, (len(dates), 2))+f.to_numpy(), index=dates, columns=["a", "b"])
    return r, f, 1-f.benchmark, dict(train_end=dates[49], holdout=["b"], lags=2)


def test_both_scales_frozen_and_holdout_excluded():
    r, f, sdf, spec = inputs()
    report, t = compare_kernels(r, f, sdf, **spec)
    x, y = f.iloc[:50, 0], r.a.iloc[:50]
    slope = y.mean()/np.mean((x-x.mean())*y)
    assert report["slope"]["benchmark"] == pytest.approx(slope)
    for kind, m in [("empirical", 1-slope*(f.benchmark-x.mean())), ("structural", sdf/sdf.iloc[:50].mean())]:
        np.testing.assert_allclose(t["kernels"][kind], m)
        got = t["errors"].loc[(kind, "b"), "euler_error"]
        assert got == pytest.approx((r.b*m).iloc[50:].mean())
    r.loc[:spec["train_end"], "b"] *= 500
    sdf.iloc[65:] = 300
    f.iloc[65:] += 1
    r.iloc[65:] = -100
    short, other = compare_kernels(r, f, sdf, **spec, as_of=r.index[64])
    assert short["slope"] == report["slope"]
    pd.testing.assert_frame_equal(other["kernels"], t["kernels"].iloc[:65])


@pytest.mark.parametrize("case", ["negative", "misaligned", "nan"])
def test_bad_kernel(case):
    r, f, sdf, spec = inputs()
    if case == "misaligned":
        sdf = sdf.iloc[1:]
    else:
        sdf.iloc[-1] = -1 if case == "negative" else np.nan
    with pytest.raises(ValueError):
        compare_kernels(r, f, sdf, **spec)


def test_historical_clock_and_embargo(monkeypatch):
    from qfe_infra.economics import study
    from qfe_infra.datasets.macro import Observation
    from qfe_infra.datasets.calendar import expected_sessions
    days = sorted(expected_sessions("XNAS", pd.Timestamp("2022-03-31").date(), pd.Timestamp("2024-12-31").date()))
    dates = pd.DatetimeIndex(days, tz="UTC")
    daily = pd.DataFrame(np.random.default_rng(772).normal(.0002, .01, (len(days), 3)), index=dates,
                         columns=["AAPL", "MSFT", "AMZN"])
    class Panel:
        metadata = {}
        def history(self, *args, **kwargs):
            return daily
    monkeypatch.setattr(pricing_study.MarketPanel, "from_snapshot", lambda path: Panel())
    rows = []
    for q in pd.period_range("2014Q3", "2024Q4", freq="Q"):
        stamp = (q+1).start_time.tz_localize("UTC")+pd.Timedelta(days=20)
        rows.append(Observation(study.TARGET, q.start_time.date(), 2., study.UNITS[study.TARGET],
                                None, stamp, stamp, "first", "fixture"))
    monkeypatch.setattr(study, "archived_gdp", lambda *args, **kw: (rows, {}))
    s, t = pricing_study._historical("snapshot", "archive")
    assert (s["train"], s["test"]) == (6, 4)
    assert t["sample"].first_release.iloc[5] < pd.Timestamp("2024-01-01", tz="UTC")
    assert t["sample"].index[6].year == 2024
    daily.iloc[-20, 1] = np.nan
    with pytest.raises(ValueError, match="calendar"):
        pricing_study._historical("snapshot", "archive")


def test_price_report(tmp_path):
    if not shutil.which("julia") or not (DEPOT/"packages/JSON").is_dir():
        pytest.skip("CE1 Julia environment required")
    cmd = [sys.executable, "examples/equilibrium.py", "--output-dir", str(tmp_path)]
    path = Path(subprocess.check_output(cmd, text=True).strip())
    d = json.loads(path.read_text())
    assert d["synthetic"]["test"] == 240 and "historical" not in d
    data = pd.read_csv(path.parent/"sample.csv")
    np.testing.assert_array_equal(data.state[1:], (data.branch//2).iloc[:-1])
    assert len(pd.read_csv(path.parent/"products.csv")) == 480
