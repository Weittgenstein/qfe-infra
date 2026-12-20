from dataclasses import replace
from decimal import Decimal as D

import pytest

from examples.margin_account import check, stress
from qfe_infra.accounts.audit import reconcile_equities
from qfe_infra.accounts.equity import Policy, replay_equities


def test_weekend_deficit_and_delayed_cover():
    rows = check()
    assert rows[0].reserved == 8502 and not rows[0].fills
    assert rows[1].balance.debit == 2002 and rows[1].balance.cash == 2998
    assert rows[2].interest == D("1.20") and rows[2].borrow_fee == D("1.50")
    assert rows[2].balance.deficit == D("874.70") and not rows[2].fills
    assert rows[3].positions == (("B", -50),) and rows[3].balance.deficit == 0
    assert rows[3].fills[0].signed == -120 and rows[3].fills[0].price == 68
    assert rows[4].fills[0].signed == 50 and rows[4].fills[0].price == 160
    assert [s.liquidating for s in rows] == [False, False, True, True, False]
    assert not rows[-1].positions and rows[-1].balance.nav == D("3150.95")
    assert sum(s.interest + s.borrow_fee for s in rows) == D("5.05")
    s = stress()
    s["sessions"] = s["sessions"][:3]
    assert replay_equities(**s) == rows[:3]


@pytest.mark.parametrize("index", [0, 1])
def test_check_stock_loan_at_submission_and_open(index):
    s = stress()
    s["sessions"][index] = replace(s["sessions"][index], short_limits={"B": 49})
    rows = replay_equities(**s)
    assert rows[index].updates[-1].reason == "stock loan unavailable"
    assert all(f.order.symbol != "B" for row in rows for f in row.fills)
    assert reconcile_equities(rows, **s)


def test_recall_blocks_new_orders_and_requires_cover():
    s = stress()
    s["orders"] = [s["orders"][1], replace(s["orders"][0], datetime="2024-03-11")]
    s["sessions"][2] = replace(s["sessions"][2], closes={"A": 100, "B": 101}, short_limits={})
    rows = replay_equities(**s)
    assert rows[2].liquidating and not rows[2].balance.deficit
    assert rows[2].updates[0].reason == "liquidation"
    assert not rows[3].fills and rows[4].fills[0].order.strategy_id == "liquidation"
    assert reconcile_equities(rows, **s)


def test_insolvent_after_gap_does_not_create_cash():
    s = stress()
    s["sessions"][3] = replace(s["sessions"][3], opens={"A": 5, "B": 300})
    rows = replay_equities(**s)
    assert not rows[3].positions and rows[3].balance.deficit == -rows[3].balance.nav > 0
    assert rows[-1].interest > 0 and rows[-1].liquidating and not rows[-1].fills
    assert reconcile_equities(rows, **s)


def test_initial_margin_and_gap_cannot_spend_other_reservations():
    s = stress()
    s["sessions"][1] = replace(s["sessions"][1], opens={"A": 150, "B": 100})
    rows = replay_equities(**s)
    assert rows[1].updates[0].reason == "initial margin"
    assert rows[1].positions == (("B", -50),)
    assert reconcile_equities(rows, **s)
    s["policy"] = Policy()
    assert replay_equities(**s)[0].updates[0].reason == "initial margin"


@pytest.mark.parametrize("field", ["interest", "borrow_fee", "commissions", "fills", "positions",
                                   "debit", "nav", "maintenance", "initial", "deficit", "cash",
                                   "reserved", "available", "liquidating"])
def test_detect_altered_margin_statement(field):
    s = stress()
    rows = list(replay_equities(**s))
    row = rows[3]
    if hasattr(row.balance, field):
        balance = replace(row.balance, **{field: getattr(row.balance, field) + 1})
        rows[3] = replace(row, balance=balance)
    else:
        old = getattr(row, field)
        rows[3] = replace(row, **{field: () if isinstance(old, tuple) else old + 1})
    with pytest.raises(ValueError, match="mismatch"):
        reconcile_equities(rows, **s)


@pytest.mark.parametrize("bad", [dict(initial=0), dict(initial=2), dict(initial=".25", maintenance=".5"),
                                 dict(debit_rate=-1), dict(borrow_rate="NaN"), dict(minimum="0.001")])
def test_invalid_policy(bad):
    with pytest.raises(ValueError):
        Policy(**bad)


def test_invalid_schedule_and_orders():
    s = stress()
    sessions = s["sessions"]
    for invalid in [[], sessions[::-1], sessions * 2, [sessions[0], replace(sessions[1], closes={"A": 10},
                                                                          opens={}, short_limits={})]]:
        with pytest.raises(ValueError):
            replay_equities(invalid, [], capital=100)
    for invalid in [s["orders"] * 2, [replace(s["orders"][0], datetime="2024-03-03")],
                    [replace(s["orders"][0], order_id="forced-A")]]:
        with pytest.raises(ValueError):
            replay_equities(sessions, invalid, capital=100)
    with pytest.raises(ValueError):
        replace(sessions[1], short_limits={"A": True})
