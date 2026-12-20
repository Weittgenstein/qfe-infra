from dataclasses import replace
from datetime import date
from decimal import Decimal as D
import random

import pytest

from examples.margin_account import stress
from examples.order_replay import check, partial
from qfe_infra.accounts.audit import reconcile_equities
from qfe_infra.accounts.equity import Amend, Cancel, replay_equities


def test_partial_reprice_amend_and_cancel():
    rows = check()
    fills = [f for r in rows for f in r.fills]
    assert [f.quantity for f in fills] == [3, 4, 2]
    assert [f.sequence for f in fills] == [1, 2, 3]
    assert [f.fee for f in fills] == [1, D(".4"), D(".4")]
    assert [f.order.quantity for f in fills] == [10, 12, 12]
    assert [s.status for s in rows[1].updates] == ["PARTIAL", "REPRICED", "REPLACED"]
    assert [r.reserved for r in rows] == [102, D("100.4"), 61, 0, 0]
    assert all(r.available == r.balance.cash - r.reserved >= 0 for r in rows)
    final = rows[3].updates[-1]
    assert (final.filled, final.leaves, final.remaining, final.revision) == (9, 0, 3, 2)
    assert final.status == "CANCELLED" and not rows[-1].fills
    assert rows[-1].positions == (("A", 9),) and rows[-1].balance.cash == D("98.2")


def test_unauthorized_size_increase_leaves_original_working():
    s = partial()
    s["orders"][1] = replace(s["orders"][1], quantity=100)
    s["orders"].pop()
    rows = replay_equities(**s)
    assert rows[1].updates[-1].status == "AMEND_REJECTED"
    assert rows[1].working[0].revision == 1 and rows[1].reserved == 78
    assert rows[-1].updates[-1].status == "FILLED" and rows[-1].positions == (("A", 10),)
    assert sum(r.commissions for r in rows) == 2
    assert reconcile_equities(rows, **s)


def test_decrease_and_zero_capacity_carry_to_fill():
    s = partial()
    s["orders"][1] = replace(s["orders"][1], quantity=5)
    s["orders"].pop()
    s["sessions"][2] = replace(s["sessions"][2], capacity={"A": 0})
    rows = replay_equities(**s)
    assert rows[1].reserved == 22 and rows[2].reserved == 24 and not rows[2].fills
    assert rows[3].positions == (("A", 5),) and rows[3].commissions == 0
    assert reconcile_equities(rows, **s)


@pytest.mark.parametrize("command", [Amend(date(2024, 3, 5), "buy", 1, 3),
                                     Cancel(date(2024, 3, 6), "buy", 1),
                                     Cancel(date(2024, 3, 8), "buy", 2),
                                     Cancel(date(2024, 3, 6), "unknown", 2)])
def test_no_overwrite_of_fills_and_stale_or_terminal_commands(command):
    s = partial()
    s["orders"].insert(1 if isinstance(command, Amend) else 2, command)
    with pytest.raises(ValueError):
        replay_equities(**s)


def test_cancel_balance_on_gap_and_block_concurrent_order():
    s = partial()
    order = s["orders"][0]
    s["orders"] = [order, replace(order, order_id="another")]
    s["sessions"][2] = replace(s["sessions"][2], opens={"A": 50})
    rows = replay_equities(**s)
    assert rows[0].updates[-1].reason == "symbol pending"
    status, = rows[2].updates
    assert (status.status, status.filled, status.remaining, status.reserved) == ("CANCELLED", 3, 7, 0)
    assert rows[-1].balance.cash == 169
    assert reconcile_equities(rows, **s)


def test_forced_sales_respect_capacity_and_repeat():
    s = stress()
    s["sessions"][3] = replace(s["sessions"][3], capacity={"A": 10})
    rows = replay_equities(**s)
    assert rows[3].fills[0].signed == -10
    assert [f.signed for f in rows[4].fills] == [-110, 50]
    assert not rows[-1].positions
    assert reconcile_equities(rows, **s)


def test_fragmentation_invariance_at_flat_prices():
    rng = random.Random(1505)
    for _ in range(100):
        s = partial()
        s["sessions"] = [replace(t, opens={"A": 10}, closes={"A": 10},
                                 capacity={"A": rng.randrange(0, 7)}) for t in s["sessions"]]
        s["orders"] = s["orders"][:1]
        rows = replay_equities(**s)
        shares = min(10, sum(t.capacity["A"] for t in s["sessions"][1:]))
        fee = max(D(".20") * shares, D(1)) if shares else 0
        assert rows[-1].balance.cash == 200 - shares * 10 - fee
        assert rows[-1].available == 98
        assert reconcile_equities(rows, **s)


@pytest.mark.parametrize("field", ["price", "quantity", "sequence", "fee"])
def test_detect_fragment_tampering(field):
    s = partial()
    rows = list(replay_equities(**s))
    fill, = rows[2].fills
    rows[2] = replace(rows[2], fills=(replace(fill, **{field: getattr(fill, field) + 1}),))
    with pytest.raises(ValueError, match="mismatch"):
        reconcile_equities(rows, **s)
