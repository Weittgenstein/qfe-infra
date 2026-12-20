from dataclasses import replace
from datetime import date
from decimal import Decimal as D
import json

import pandas as pd
import pytest

from qfe_infra._reports import save_tables
from qfe_infra.accounts import capacity as c


@pytest.fixture(scope="module")
def stress():
    return c.capacity_study()


def test_ledger_shortfall_and_frozen_orders(stress, tmp_path):
    report, data = stress
    folder = save_tables(tmp_path, report, data)
    assert json.loads((folder/"summary.json").read_text())["reconciled_accounts"] == 540
    assert len(pd.read_csv(folder/"frontier.csv")) == len(c.GRID)*len(c.SCENARIOS)
    assert len(data["plan"]) == 24
    orders = data["orders"]
    accounts = data["accounts"]
    assert (orders.groupby(level=["capital", "decision_day", "symbol"]).target.nunique() == 1).all()
    assert orders.opportunity.min() < 0 < orders.opportunity.max()
    assert accounts.delay.min() < 0 < accounts.delay.max()
    assert accounts.interest.max() > 0 and accounts.borrow.max() > 0
    for row in accounts.itertuples():
        assert row.paper_pnl - row.pnl == row.shortfall == sum(getattr(row, k) for k in c.COSTS)
    for leg in orders.itertuples():
        assert abs(leg.target) == (abs(leg.routed)+leg.loan_blocked+leg.volume_blocked)
        if leg.filled:
            assert leg.rounding >= 0 and leg.rounding < abs(leg.filled)*D(".01")
            assert leg.filled*(leg.execution-leg.raw_open) == leg.spread+leg.impact+leg.rounding
            assert leg.filled*(leg.mark-leg.execution) == (
                leg.target*(leg.mark-leg.decision)-leg.delay-leg.opportunity
                -leg.spread-leg.impact-leg.rounding)
        else:
            assert leg.execution is None
    assert accounts.loc["dated"].borrow.eq(0).all()
    assert report["dated_missing_days"] == 12
    assert data["frontier"].loc["dated"].passed.isna().all()
    assert report["capacity"]["dated"] == dict(last_passing=None, first_breach=None)
    assert report["scenario_envelope"] == [100_000, 5_000_000]


def test_independent_hand_example_and_weekend():
    days = (date(2019, 1, 3), date(2019, 1, 4), date(2019, 1, 7))
    legs = [c.Leg("A", D(100), D(100000), D("1.1")), c.Leg("B", D(50), D(100000), D("-.4"))]
    closes = [dict(A=D(a), B=D(b)) for a,b in [(100, 50), (104, 48), (99, 42)]]
    stamp = "2019-01-03T20:00Z"
    loan = c.Locate(days[0], "B", stamp, stamp, 400, ".365")
    scenario = c.Scenario("test", 0, 0, ".01", ".365")
    row, orders, ledger = c._trial(days, closes, dict(A=D(102), B=D(49)), legs, 100000, scenario, loan)
    assert orders["A"]["volume_blocked"] == 100
    assert orders["B"]["loan_blocked"] == 400
    assert ledger[0]["cash"] == 100000 and ledger[0]["positions"] == "{}"
    assert ledger[1]["cash"] == 100000-102000+19600-14
    assert ledger[1]["debit"] == 1614
    assert row["interest"] == D("4.84") and row["borrow"] == D("57.60")
    assert row["delay"] == 2400 and row["opportunity"] == 3100
    assert row["paper_pnl"] == 5300 and row["pnl"] == D("-276.44")
    assert row["shortfall"] == D("5576.44")


def test_publication_receipt_cutoff_and_csv(tmp_path):
    path = tmp_path/"loan.csv"
    path.write_text("day,symbol,published_at,available_at,shares,annual\n"
                    "2019-01-02,BBB,2019-01-02T19:00Z,2019-01-02T20:00Z,0,0\n"
                    "2019-01-02,BBB,2019-01-02T20:00Z,2019-01-02T22:00Z,500,\n"
                    "2019-01-02,BBB,2019-01-02T23:00Z,2019-01-02T20:00Z,,.02\n")
    offers = c.read_locates(path)
    d = date(2019, 1, 2)
    assert c.visible(offers, d, "BBB", "2019-01-02T19:00Z") is None
    assert c.visible(offers[::-1], d, "BBB", "2019-01-02T21:00Z") == offers[0]
    assert c.visible(offers, d, "BBB", "2019-01-02T22:00Z") == offers[1]
    assert c.visible(offers, d, "BBB", "2019-01-02T23:00Z") == offers[2]
    with pytest.raises(ValueError, match="Ambiguous"):
        c.visible([*offers, replace(offers[0], shares=1)], d, "BBB", "2019-01-02T21:00Z")


@pytest.mark.parametrize("shares,rate,missing", [(500, None, "rate"), (None, "0", "quantity"),
                                                  (0, "0", "")])
def test_zero_known_vs_missing(shares, rate, missing):
    day = date(2019, 1, 2)
    stamp = "2019-01-02T21:00Z"
    loan = c.Locate(day, "B", stamp, stamp, shares, rate)
    row = c._route(c.Leg("B", D(50), D(100000), D("-.4")), 100000, D(49), c.SCENARIOS[0], loan)
    assert row["missing"] == missing and row["routed"] == 0 and row["loan_blocked"] == 800


def test_loan_revision_and_large_quantities(stress):
    _, tables = stress
    offers = [c.Locate(d, s, row.close, row.close, 2**53+1, ".03")
              for (d,s), row in tables["plan"].iterrows() if row.weight < 0]
    report, result = c.capacity_study(offers=offers)
    assert report["dated_missing_days"] == 0 and report["capacity"]["dated"]["last_passing"]
    assert set(result["orders"].loc["dated"].loan_shares.dropna()) == {str(2**53+1)}
    late = [replace(r, shares=0, published_at=r.published_at-pd.Timedelta(hours=1),
                    available_at=r.available_at+pd.Timedelta(seconds=1)) for r in offers]
    second, _ = c.capacity_study(offers=late+offers)
    assert second["frozen_sha256"] == report["frozen_sha256"]
    assert second["visible_orders_sha256"] == report["visible_orders_sha256"]


def test_execution_day_cannot_enter_plan_or_adv():
    bars = c.synthetic()
    w, _ = next(c._windows())
    for s in bars:
        bar = bars[s][w[-2]]
        bars[s][w[-2]] = replace(bar, volume=1, open=bar.high+5, high=bar.high+5)
    first, a = c._run(c.synthetic(), ())
    second, b = c._run(bars, ())
    # A later month's ADV can include the changed observation.
    pd.testing.assert_frame_equal(a["plan"].iloc[:2], b["plan"].iloc[:2])
    assert a["orders"].iloc[0].limit == b["orders"].iloc[0].limit
    assert first["visible_orders_sha256"] != second["visible_orders_sha256"]


def test_capacity_is_a_contiguous_grid_and_may_be_censored():
    assert c._ladder(pd.DataFrame(dict(passed=[True, False, True]), index=[1, 2, 3])) == {
        "last_passing": 1, "first_breach": 2}
    bars = {s: {d: replace(b, volume=1000) for d, b in rows.items()} for s, rows in c.synthetic().items()}
    summary, _ = c._run(bars, ())
    assert summary["scenario_envelope"] is None
    assert summary["capacity"]["central"] == dict(last_passing=None, first_breach=100_000)


@pytest.mark.parametrize("offset,change", [(-2, {"div_cash": 1}), (-1, {"volume": 0}),
                                             (-6, {"split_factor": 2}), (-3, {"volume": 0})])
def test_fixed_sample_rejects_unsupported_windows(offset, change):
    bars = c.synthetic()
    days, _ = next(c._windows())
    day = days[offset]
    bars["AAA"][day] = replace(bars["AAA"][day], **change)
    with pytest.raises(ValueError):
        c._run(bars, ())
