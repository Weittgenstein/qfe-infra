from dataclasses import FrozenInstanceError, replace
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from qfe_infra.accounts import operating_risk as risk, sleeves
from qfe_infra.accounts.equity import Session


def test_daily_clock_and_rolling_covariance():
    tape = sleeves.synthetic(periods=33)
    assert risk.covariance(tape[:10]) is None
    for window in (tape[:11], tape):
        prices = pd.DataFrame([s.closes for s in window[-21:]], dtype=float)
        expected = prices.pct_change(fill_method=None).dropna().cov()*252
        expected = .8*expected + .2*np.diag(np.diag(expected)) + np.eye(3)*1e-8
        pd.testing.assert_frame_equal(risk.covariance(window), expected, atol=1e-14, rtol=1e-12)
    assert risk.covariance(tape).equals(risk.covariance(tape[-21:]))
    with pytest.raises(ValueError):
        risk.covariance([tape[0], tape[0]])
    with pytest.raises(ValueError):
        risk.covariance([])
    with pytest.raises(ValueError):
        risk.covariance([tape[0], Session(tape[1].day, {}, {"B": 42})])


def test_unavailable_and_zero_risk_are_distinct():
    tape = sleeves.synthetic(periods=11)
    run = sleeves.replay(tape, lambda c: "fixed")
    first, last = run.ledger[0], run.ledger[-1]
    day = risk.observe(tape[:1], first.books, first.net)
    assert day.observations == 0 and not day.alarm and not day.flags
    assert day.volatility is None and day.contributions is None
    with pytest.raises(FrozenInstanceError):
        day.alarm = True
    assert last.net.working
    day = risk.observe(tape, last.books, last.net)
    assert day.observations == 10 and not day.alarm
    assert day.volatility == 0 and day.contributions == (0., 0., 0.)
    with pytest.raises(ValueError, match="date"):
        risk.observe(tape, first.books, first.net)


def test_exact_loss_thresholds_exclude_zero_sum_capital_transfers():
    tape = sleeves.synthetic(periods=1)
    row, = sleeves.replay(tape, lambda c: None).ledger
    # Each prior NAV was 100 dollars. Cash is reallocated at the open.
    for loss, expected in [(500, ("net_loss", "book_loss")), (499, ())]:
        books = []
        for b, pnl, transfer in zip(row.books, (-loss, -400, 0), (5000, -3000, -2000), strict=True):
            cents = 10000+pnl+transfer
            books.append(replace(b, cash=cents, nav=cents, pnl=pnl, transfer=transfer))
        nav = Decimal(sum(b.nav for b in books))/100
        net = replace(row.net, balance=replace(row.net.balance, cash=nav, nav=nav))
        day = risk.observe(tape, tuple(books), net)
        assert day.net_return == (-loss-400)/30000
        assert day.book_returns == (-loss/10000, -.04, 0.)
        assert day.flags == expected and day.alarm == bool(expected)


def test_shared_names_and_negative_euler_risk():
    # A and B move oppositely. Two sleeves hold A, the smaller B sleeve hedges both.
    tape = []
    for i, session in enumerate(sleeves.synthetic(periods=11)):
        prices = {"B": 100 - 3*(i%2), "A": 100 + 3*(i%2)}
        tape.append(Session(session.day, prices, prices))
    row = sleeves.replay(tape, lambda c: None).ledger[-1]
    lots = ((10, 0), (20, 0), (0, 3))
    books = tuple(replace(b, positions=q, cash=200000-10000*sum(q), nav=200000)
                  for b, q in zip(row.books, lots, strict=True))
    net = replace(row.net, positions=(("A", 30), ("B", 3)),
                  balance=replace(row.net.balance, cash=2700, long_value=3300, nav=6000))
    result = risk.observe(tape, books, net)
    assert result.flags == ("volatility",) and result.alarm
    assert result.exposures == pytest.approx([1/6, 1/3, 1/20])
    c = risk.covariance(tape)
    assert list(c) == ["A", "B"]
    # Independently perturb each book in the portfolio standard deviation.
    def volatility(weights):
        w = np.array([weights[0]+weights[1], weights[2]])
        return np.sqrt(w @ c.to_numpy() @ w)

    w = np.array(result.exposures)
    perturbations = np.eye(3)*1e-6
    derivatives = [(volatility(w+d)-volatility(w-d))/2e-6 for d in perturbations]
    assert result.volatility == pytest.approx(volatility(w))
    assert result.contributions == pytest.approx(w*derivatives, abs=1e-10)
    assert sum(result.contributions) == pytest.approx(result.volatility)
    assert result.contributions[2] < 0


def test_missing_print_is_detected_even_without_external_order():
    tape = sleeves.synthetic(periods=1)
    tape = (replace(tape[0], opens={}),)
    row, = sleeves.replay(tape, lambda c: None).ledger
    assert risk.observe(tape, row.books, row.net).flags == ("missing_open",)


def test_cancellation_rejection_and_plan_failure():
    tape = list(sleeves.synthetic(periods=12))
    tape[-1] = replace(tape[-1], opens={s: p*100 for s, p in tape[-1].opens.items() if s != "C"})
    row = sleeves.replay(tape, lambda c: "fixed").ledger[-1]
    assert {u.status for u in row.net.updates} == {"REJECTED", "CANCELLED"}
    for update in row.net.updates:
        net = replace(row.net, updates=(update,))
        assert risk.observe(tape, row.books, net).flags == ("missing_open", "order_failure")
    row = sleeves.replay(tape[:-1], lambda c: "expand").ledger[-1]
    assert row.plan.rejection
    assert risk.observe(tape[:-1], row.books, row.net, plan_rejected=True).flags == ("plan_rejected",)


def test_monitor_checks_book_and_net_marks_on_actual_replay():
    tape = sleeves.synthetic(periods=33)
    run = sleeves.replay(tape, lambda c: "minimum")
    for i, (prior, today) in enumerate(zip(run.ledger, run.ledger[1:]), start=1):
        result = risk.observe(tape[:i+1], today.books, today.net)
        assert result.net_return == pytest.approx(float(today.net.balance.nav/prior.net.balance.nav-1))
        assert result.book_returns == pytest.approx([b.pnl/a.nav for a, b in zip(prior.books, today.books)])
    first, *rest = today.books
    for field in ("cash", "fees", "transfer", "nav"):
        bad = replace(first, **{field: getattr(first, field)+1})
        with pytest.raises(ValueError, match="Ledger mismatch"):
            risk.observe(tape, (bad, *rest), today.net)
    with pytest.raises(ValueError, match="net shares"):
        risk.observe(tape, today.books, replace(today.net, positions=()))
