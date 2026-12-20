from dataclasses import replace
from datetime import date

import pytest

from qfe_infra.corporate.accounting import benchmark
from qfe_infra.corporate.operations import CFO, Plan, Position, advance, revise, score
from qfe_infra.integration import Observation, observe

OPEN = Position(
    replace(
        benchmark()[0],
        cash=90,
        current_assets=100,
        assets=180,
        equity=140,
        short_debt=10,
        current_liabilities=10,
        long_debt=30,
    ),
    3,
    2,
    10,
)
BASE = Plan(
    orders=5,
    cancellations=1,
    output=4,
    capacity=5,
    deliveries=3,
    price=30,
    unit_cost=10,
    overhead=4,
    tax=0.2,
    coupon=0.1,
    capex=12,
    depreciation=6,
    dividend=3,
    receivables=22,
    payables=12,
    refinance=15,
    credit_limit=16,
    due_next=8,
)
END = date(2024, 3, 31)


def test_roll_inventory_credit_and_debt():
    x = advance(OPEN, BASE, END)
    # Direct cash budget. Sales 90 less 22 owed, production 40 less 12 unpaid.
    assert (x.cost_of_sales, x.interest, x.tax) == (25, 4, 10)
    assert x.closing == Position(x.closing.account, 4, 3, 25, 22, 12)
    assert x.closing.account.cash == 90 + 68 - 28 - 4 - 4 - 10 - 12 - 3 - 10 + 15
    assert x.fcfe == x.closing.account.cash - 90 + 3
    assert x.fcff == 55 - 11 + 6 - 25 - 12
    y = advance(x.closing, replace(BASE, deliveries=7, receivables=0, payables=0), date(2024, 6, 30))
    assert y.closing.inventory == 0
    assert (
        y.closing.account.cash
        == x.closing.account.cash + 210 + 22 - 40 - 12 - 4 - y.tax - y.interest - 12 + 15 - 8 - 3
    )
    assert y.closing.account.liabilities == 52


@pytest.mark.parametrize(
    "changes",
    [
        dict(deliveries=7),
        dict(cancellations=6),
        dict(tax=2),
        dict(refinance=17),
        dict(capacity=3),
        dict(payables=41),
        dict(dividend=500),
        dict(due_next=46),
        dict(price=True),
    ],
)
def test_infeasible(changes):
    with pytest.raises(ValueError):
        advance(OPEN, replace(BASE, **changes), END)


def test_revision_and_later_amendment():
    first = Observation(
        "PLANT", "cfo", CFO, 22, "2024-03-31T00:00Z", "2024-05-01T00:00Z", "2024-05-02T00:00Z", "Q1"
    )
    amended = replace(first, published_at="2024-06-01T00:00Z", value=1, source="Q1-A")
    one = observe([], as_of="2024-01-16T00:00Z")
    two = observe([], as_of="2024-02-16T00:00Z")
    forecasts = [
        revise(info, OPEN, replace(BASE, overhead=cost), target=END, method="delivery")
        for info, cost in [(one, 4), (two, 14)]
    ]
    assert [r["status"] for r in score(forecasts, two)] == ["pending"] * 2
    rows = score(forecasts, observe([first, amended], as_of=amended.known_at))
    assert [r["error"] for r in rows] == [0, -8]
    assert rows[0]["information"] != rows[1]["information"]
    with pytest.raises(ValueError):
        score(forecasts * 2, two)
    with pytest.raises(ValueError):
        revise(observe([], as_of="2023-01-01T00:00Z"), OPEN, BASE, target=END, method="x")
    with pytest.raises(ValueError):
        score(forecasts, observe([replace(first, role="estimated", method="self")], as_of=first.known_at))


def test_quarter_end_and_first_label_are_independent_of_time_within_reporting_date():
    with pytest.raises(ValueError, match="quarter end"):
        advance(OPEN, BASE, date(2026, 3, 31))
    first = Observation(
        "PLANT", "cfo", CFO, 22, "2024-03-31T23:59Z", "2024-05-01T00:00Z", "2024-05-02T00:00Z", "Q1"
    )
    update = replace(first, value=30, period_end="2024-03-31T00:00Z", published_at="2024-06-01T00:00Z")
    f = revise(observe([], as_of="2024-02-16T00:00Z"), OPEN, BASE, target=END, method="delivery")
    assert score([f], observe([first, update], as_of=update.known_at))[0]["error"] == 0
    with pytest.raises(ValueError, match="Ambiguous"):
        score([f], observe([first, replace(update, published_at=first.published_at)], as_of=update.known_at))
