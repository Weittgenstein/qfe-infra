import pytest

from qfe_infra.investment import Account, Intent, Put, audit
from qfe_infra.investment.execution import Liquidity, capacity_intent, execute, execution_study, net_orders

ARGS = dict(decision_at="2025-01-02T21:00Z", open_at="2025-01-03T14:30Z")
LATER = dict(decision_at="2025-01-03T21:00Z", open_at="2025-01-06T14:30Z")


def test_matched_benchmark_and_capacity_costs():
    rows = execution_study()
    # 30 lots -> 6, 15, 9. Best venue near 3,6,3 and second near 1,4,3.
    # Twenty near at 1 or 2 cents and four outer at 3 cents plus commission.
    assert [r["shortfall"] for r in rows[:3]] == [68, 66, 64]
    assert rows[2]["net_gain"] == 8*24-64
    assert rows[6]["filled"] == 18 and rows[6]["shortfall"] == 60+6*8
    assert rows[10]["requested"] == 24 and rows[11]["requested"] == 18
    assert rows[10]["net_gain"] == rows[11]["net_gain"]
    assert rows[-1]["requested"] == 12 and rows[-1]["trading_cost"] == 24


@pytest.mark.parametrize("rule", ["twap", "vwap", "optimal"])
def test_shortfall_and_sell_before_buy(rule):
    book = Account(10500)
    intent = net_orders(book.positions, [{"A": 140}, {"A": -40}])
    result = execute(book, intent, close_prices={"A": 99}, open_prices={"A": 101},
                     depth={"A": 60}, rule=rule, deadline_prices={"A": 110}, **ARGS)
    assert book.positions == {"A": 60}
    assert result["filled"] == 60 and result["unfilled"] == 40
    assert result["fees"] == 60 and result["gap"] == 120
    paper = book.initial + 100*(110-99)
    assert paper-book.nav({"A": 110}) == result["shortfall"]
    final = execute(book, Intent("REBALANCE", {"A": 0, "B": 70}), close_prices={"A": 110, "B": 110},
                    open_prices={"A": 100, "B": 111}, depth={"A": 45, "B": 140}, rule=rule,
                    deadline_prices={"A": 90, "B": 120}, **LATER)
    assert book.positions == {"A": 15, "B": 70}
    assert final["parents"][0]["symbol"] == "A"
    assert final["parents"][0]["opportunity"] == 300
    assert audit(book)["fees"] == 175
    assert final["gap"] == 520 and final["unfilled"] == 15
    assert final["shortfall"] == 820+final["trading_cost"]


def test_no_intraday_opt_in_for_unsupported_targets():
    book = Account(10000)
    assert net_orders({}, [{"A": 1}, {"A": -1}]).action == "HOLD"
    order = capacity_intent(book, {"A": 30}, {"A": 2}, {"A": Liquidity(30)})
    assert order.action == "HOLD"
    with pytest.raises(ValueError):
        net_orders({}, [{"A": -1}])
    with pytest.raises(ValueError):
        execute(book, Intent("ABSTAIN"), close_prices={}, open_prices={}, depth={},
                decision_at=ARGS["open_at"], open_at=ARGS["open_at"])
    assert not book.events
    for k in ("ABSTAIN", "HOLD"):
        result = execute(book, Intent(k), close_prices={}, open_prices={}, depth={},
                         **(ARGS if k == "ABSTAIN" else LATER))
        assert result["filled"] == 0 and result["action"] == k
    audit(book)


def test_gap_costs_and_expiry_across_multiple_stock_and_put_positions():
    p = Put("X", "INDEX", 10_000, "2025-03-21T20:00Z")
    book = Account(100_000, puts=(p,))
    prices = {"A": 1000, "B": 2000, "X": 100}
    result = execute(book, Intent("REBALANCE", {"A": 50, "B": 10, "X": 1}),
                     close_prices=prices, open_prices=prices, rule="optimal",
                     depth=dict.fromkeys(prices, 200), **ARGS)
    assert result["shortfall"] == 60*2+100+1
    assert book.nav(prices) == book.initial-result["shortfall"]
    assert book.positions == {"A": 50, "B": 10, "X": 1}
    book.expire(p.expiry, {"INDEX": 9800})
    assert audit(book)["cash"] == 39779


def test_authorized_quantity_does_not_override_name_cap_after_price_gap():
    from qfe_infra.investment import Mandate

    prices = {"A": 100}
    book = Account(10000, mandate=Mandate(max_name=1000))
    intent = Intent("REBALANCE", {"A": 10})
    stats = execute(book, intent, close_prices=prices, open_prices={"A": 200}, depth={"A": 100}, **ARGS)
    assert stats["filled"] == 4 and stats["unfilled"] == 6
    assert audit(book)["positions"] == {"A": 4}

    # Lower-level submissions go through the same gate independently of the scheduler.
    other = Account(10000, mandate=Mandate(max_name=1000))
    other.approve(intent, ARGS["decision_at"], prices)
    with pytest.raises(ValueError, match="capacity"):
        other.submit("A", 5, 201, ARGS["open_at"])


@pytest.mark.parametrize("sale_depth, expected", [(0, 0), (4, 1), (10, 9)])
def test_cannot_spend_unfilled_hedge_budget(sale_depth, expected):
    from qfe_infra.investment import Mandate

    puts = tuple(Put(k, "INDEX", 1000, "2025-04-03T21:00Z", multiplier=1) for k in ("X", "Y"))
    book = Account(10000, mandate=Mandate(max_premium=1040), puts=puts)
    marks = {"X": 100, "Y": 100}
    execute(book, Intent("REBALANCE", {"X": 10}), close_prices=marks, open_prices=marks,
            depth={"X": 100}, **ARGS)
    assert book.positions == {"X": 10}
    # Decision envisages replacing all X. At the open X jumps to 150.
    execute(book, Intent("REBALANCE", {"X": 0, "Y": 10}), close_prices=marks,
            open_prices={"X": 150, "Y": 105}, depth={"X": sale_depth, "Y": 100}, **LATER)
    assert book.positions.get("Y", 0) == expected
    assert book.positions.get("X", 0) == 10-sale_depth
    audit(book)


def test_cap_breach_allows_partial_deleveraging():
    from qfe_infra.investment import Mandate

    book = Account(10000, mandate=Mandate(max_name=2000))
    execute(book, Intent("REBALANCE", {"A": 10}), close_prices={"A": 100}, open_prices={"A": 100},
            depth={"A": 100}, **ARGS)
    stats = execute(book, Intent("REDUCE", {"A": 9}), close_prices={"A": 250}, open_prices={"A": 250},
                    depth={"A": 10}, **LATER)
    assert stats["filled"] == 1 and audit(book)["positions"] == {"A": 9}
