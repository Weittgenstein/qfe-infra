import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from qfe_infra.microstructure.interactive import TARGET, book_session, book_study


def test_manual_first_slice_and_feedback():
    args = [1]*8, [1]*8
    base = book_session(*args, "absent")
    fixed = book_session(*args, "fixed")
    adaptive = book_session(*args, "adaptive")
    assert [(f.exchange_ns, f.price, f.qty) for f in fixed.fills[:3]] == [
        (6, 10001, 1), (6, 10007, 2), (8, 10007, 1)]
    assert [(f.exchange_ns, f.price, f.qty) for f in adaptive.fills[:2]] == [
        (6, 10001, 1), (8, 10007, 1)]
    assert all(r.accounts["outside"]["position"] == 8 for r in (base, fixed, adaptive))
    assert [r.accounts["buyer"]["position"] for r in (base, fixed, adaptive)] == [0, 24, 24]
    assert adaptive.accounts["buyer"]["equity"] < -48  # must sweep the last slice
    assert fixed.requests[0]["trader"] == "depth"
    # Public order replenishment responds to depletion, not to an invisible customer order.
    first = [r for r in fixed.requests if r["trader"] == "replenisher"][0]
    assert first["arrival_ns"] == 11 and first["price"] == 10001


@pytest.mark.parametrize("rule", ["fixed", "adaptive", "absent"])
def test_late_external_order_invisible_to_earlier_decisions(rule):
    left = book_session([4]*8, [2]*8, rule)
    right = book_session([4]*5+[6]*3, [2]*4+[6]*4, rule)
    cutoff = 4*20+7
    for field, timestamp in [("observations", "now"), ("fills", "exchange_ns"), ("tape", "exchange_ns")]:
        prefix = lambda s: [v for v in getattr(s, field) if getattr(v, timestamp) <= cutoff]
        assert prefix(left) == prefix(right)
    assert left.fills != right.fills


def test_exogenous_sends_identical_and_cost_matches_counterfactual():
    meta, tables = book_study()
    df = tables["outcomes"]
    assert len(df) == 3*meta["paths"]
    assert (df.xs("adaptive", level=1).buyer_lots == TARGET).all()
    assert (df.xs("fixed", level=1).buyer_lots == TARGET).all()
    baseline = df.xs("absent", level=1)
    q = tables["quotes"]
    pd.testing.assert_series_equal(q.mid.groupby(level=[0, 1]).mean().sort_index(),
                                   df.mean_mid.sort_index(), check_names=False)
    paired = df.net_cost.unstack()
    gap = paired.adaptive-paired.fixed
    assert meta["adaptive_minus_fixed"] == pytest.approx(gap.mean())
    assert meta["paired_se"] == pytest.approx(np.std(gap, ddof=1)/np.sqrt(len(gap)))
    for rule in ("fixed", "adaptive"):
        results = df.xs(rule, level=1)
        assert (results.mean_mid_change == results.mean_mid-baseline.mean_mid).all()
        assert results.outside_cost_change.abs().max() > 0
        assert results.replenisher_fills_change.abs().max() > 0
    orders = tables["first_orders"]
    schedules = [g[g.trader.isin(["depth", "outside"])].reset_index(drop=True)
                 for _, g in orders.groupby(level=0)]
    for frame in schedules[1:]:
        pd.testing.assert_frame_equal(schedules[0], frame)


@pytest.mark.parametrize("case", [([1]*7, "fixed"), ([0]*8, "absent"), ([1]*8, "unknown")])
def test_bad_scenario(case):
    with pytest.raises(ValueError):
        book_session(case[0], [1]*8, case[1])


def test_all_markets_offline(tmp_path):
    summary = Path(subprocess.check_output([sys.executable, "examples/interactive_markets.py",
                                           "--output-dir", tmp_path], text=True).strip())
    report = json.loads(summary.read_text())
    assert report["population"]["max_ce8_error"] < 1e-11
    assert report["book"]["means"]["absent"]["buyer_lots"] == 0
    assert len(list(summary.parent.glob("*.csv"))) == 12
