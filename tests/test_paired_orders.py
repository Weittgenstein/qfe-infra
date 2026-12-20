from dataclasses import replace
from datetime import date
from fractions import Fraction

import pandas as pd
import pytest

from examples.account_parity import check as parity
from examples.paired_orders import check, scenario
from qfe_infra.accounts.audit import reconcile_equities
from qfe_infra.accounts.equity import Amend, Cancel, Session, replay_equities
from qfe_infra.universe import MarketPanel


def test_failed_pair_keeps_executed_exposure_and_releases_cash():
    rows = check("pair")
    assert [r.reserved for r in rows] == [202, 100, 0, 0]
    assert rows[1].groups[0].unmatched == (2, 0)
    final = rows[-1]
    group, = final.groups
    assert group.status == "FAILED" and group.leg_status == ("FILLED", "CANCELLED")
    assert group.signed == (10, -2) and group.unmatched == (6, 0)
    assert group.gross == 140 and group.net == group.residual_gross == 60
    assert final.positions == (("A", 10), ("B", -2))
    assert final.balance.nav == 494 and not final.working


def test_linked_waits_for_full_parent_then_submits_at_close():
    rows = check("linked")
    assert [r.reserved for r in rows] == [101, 40, 101, 0]
    assert [r.groups[0].leg_status[1] for r in rows] == ["WAITING", "WAITING", "SUBMITTED", "CANCELLED"]
    assert rows[2].working[0].order.datetime.date() == rows[2].day
    assert rows[-1].groups[0].residual_gross == 100
    assert rows[-1].positions == (("A", 10),) and rows[-1].balance.nav == 495


@pytest.mark.parametrize("mode", ["pair", "linked"])
def test_recovery_of_second_quote_changes_only_future(mode):
    s = scenario(mode)
    before = replay_equities(**s)
    i = 2 if mode == "pair" else 3
    s["sessions"][i] = replace(s["sessions"][i], opens={"A": 11, "B": 20})
    rows = replay_equities(**s)
    assert before[:i] == rows[:i]
    assert rows[-1].groups[0].status == "COMPLETE"
    assert rows[-1].groups[0].unmatched == (0, 0)
    assert rows[-1].positions == (("A", 10), ("B", -5))
    assert reconcile_equities(rows, **s)


@pytest.mark.parametrize("mode", ["pair", "linked"])
def test_first_leg_missing_prevents_peer_from_trading(mode):
    s = scenario(mode)
    s["sessions"][1] = replace(s["sessions"][1], opens={"B": 20})
    rows = replay_equities(**s)
    assert not any(r.fills for r in rows)
    assert rows[1].groups[0].leg_status == ("CANCELLED", "CANCELLED")
    assert rows[1].reserved == 0
    assert reconcile_equities(rows, **s)


@pytest.mark.parametrize("mode", ["pair", "linked"])
def test_manual_cancel_also_stops_peer_including_dormant_child(mode):
    s = scenario(mode)
    s["orders"].append(Cancel(date(2024, 3, 5), "hedge", 1))
    rows = replay_equities(**s)
    assert rows[1].groups[0].leg_status == ("CANCELLED", "CANCELLED")
    assert not rows[1].working and not rows[2].fills and not rows[-1].reserved
    assert reconcile_equities(rows, **s)


def test_rejected_short_loan_cancels_partially_filled_peer():
    s = scenario("pair")
    s["sessions"][1] = replace(s["sessions"][1], short_limits={})
    rows = replay_equities(**s)
    assert rows[1].groups[0].leg_status == ("CANCELLED", "REJECTED")
    assert not rows[1].reserved and rows[1].positions == (("A", 6),)
    assert rows[-1].groups[0].residual_gross == 60
    assert reconcile_equities(rows, **s)


def test_rejected_second_leg_at_submission_releases_first_reservation():
    s = scenario("pair")
    s["capital"] = 200
    rows = replay_equities(**s)
    assert not rows[0].reserved and rows[0].groups[0].status == "FAILED"
    assert not any(r.fills for r in rows)
    assert reconcile_equities(rows, **s)


def test_close_repricing_cannot_resurrect_a_cancelled_peer():
    s = scenario("pair")
    s["sessions"][1] = replace(s["sessions"][1], closes={"A": 100, "B": 21}, capacity={"A": 0, "B": 0})
    rows = replay_equities(**s)
    assert not rows[1].working and not rows[1].reserved
    assert not any(r.fills for r in rows)
    assert reconcile_equities(rows, **s)


def test_ratio_after_quantity_revision_is_exact():
    s = scenario("pair")
    s["orders"].append(Amend(date(2024, 3, 5), "hedge", 1, 7))
    s["sessions"][2] = replace(s["sessions"][2], capacity={"A": 0})
    rows = replay_equities(**s)
    assert rows[1].groups[0].targets == (10, 7)
    assert rows[2].groups[0].unmatched == (Fraction(22, 7), 0)
    assert rows[2].groups[0].residual_gross == Fraction(220, 7)
    assert reconcile_equities(rows, **s)


def test_linked_same_symbol_round_trip_cannot_fill_on_parent_open():
    s = scenario("linked")
    group, = s["orders"]
    s["orders"] = [replace(group, second=replace(group.second, symbol="A", quantity=10))]
    rows = replay_equities(**s)
    assert rows[2].positions == (("A", 10),) and not rows[3].positions
    assert rows[3].fills[0].signed == -10 and rows[3].groups[0].status == "COMPLETE"
    assert reconcile_equities(rows, **s)


@pytest.mark.parametrize("field", ["unmatched", "residual_gross", "status", "net", "gross", "signed"])
def test_reject_corrupt_exposure(field):
    s = scenario("pair")
    rows = list(replay_equities(**s))
    report, = rows[-1].groups
    rows[-1] = replace(rows[-1], groups=(replace(report, **{field: None}),))
    with pytest.raises(ValueError, match="group replay"):
        reconcile_equities(rows, **s)


def test_invalid_group_declarations():
    s = scenario("pair")
    group, = s["orders"]
    for change in [dict(second=group.first), dict(mode="atomic"),
                   dict(second=replace(group.second, symbol="A")),
                   dict(second=replace(group.second, datetime="2024-03-05"))]:
        with pytest.raises(ValueError):
            replace(group, **change)
    for duplicate in [group, group.first, group.second]:
        with pytest.raises(ValueError, match="Duplicate"):
            replay_equities(**dict(s, orders=[group, duplicate]))


def test_cash_replay_matches_daily_equity_book():
    report = parity()
    assert report["fills"] == 2 and report["max_abs_error_usd"] < 1e-8


def test_panel_bridge_refuses_to_silently_ignore_actions(make_config):
    config = make_config()
    path = config.csv_dir / "AAPL.csv"
    frame = pd.read_csv(path)
    frame["div_cash"], frame["split_factor"] = [0, 1, 0], 1
    frame.to_csv(path, index=False)
    panel = MarketPanel.from_csv(config.csv_dir, ("AAPL",))
    with pytest.raises(ValueError, match="corporate actions"):
        Session.from_panel(panel, panel.sessions[1])


def test_panel_bridge_preserves_utc_day_across_local_midnight(make_config):
    config = make_config()
    panel = MarketPanel.from_csv(config.csv_dir, ("AAPL",))
    stamp = panel.sessions[1]
    assert Session.from_panel(panel, stamp.tz_convert("America/New_York")) == Session.from_panel(panel, stamp)
