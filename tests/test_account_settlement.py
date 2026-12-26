"""Use exact rational checks independent of the decimal statement implementation."""
from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction
from random import Random

import pytest

from examples.settlement import at, australia, hong_kong_and_us, marked, posting
from qfe_infra.accounts.settlement import Fixing, statement


def test_two_conventions_and_currency_exposure():
    # Local economic gain = change in held securities less purchases,
    # plus net cash distributions less fees. Memos never enter wealth.
    assert australia() == 6150 - 4000 - 2100 + 100 - 15 - 3
    local_usd = 540 - 500 - 1
    local_hkd = 3200 - 3000 - 10
    gain = local_usd + local_hkd*Fraction(13, 100)
    opening_fx = 8000*(Fraction(13, 100) - Fraction(1, 8))
    flow_fx = 100*(Fraction(13, 100) - Fraction(12, 100))
    assert hong_kong_and_us() == gain + opening_fx + flow_fx


def aud(rows, day=10, marks=()):
    return statement(rows, as_of=at(day), base="AUD", marks=marks).wallets["AUD"]


def test_income_due_is_not_paid_and_late_credits_do_not_rewrite_cash():
    claim = posting("d", "dividend", "AUD", 3, "53.21", withheld=".15", due_at=at(4))
    first = posting("p1", "payment", "AUD", 4, "20.05", settles="d", received=5)
    second = posting("p2", "payment", "AUD", 6, "33.01", settles="d")
    rows = [claim, first, second]
    due, partial, paid = [aud(rows, d) for d in [4, 5, 6]]
    assert due.settled == due.available == 0
    assert due.withheld == Decimal(".15")
    assert due.nav == partial.nav == paid.nav == Fraction(5321-15, 100)
    assert partial.outstanding == {"d": Fraction(3301, 100)}
    assert partial.receivable == partial.pending_dividends == Fraction(3301, 100)
    assert not paid.outstanding and paid.settled == paid.available == paid.nav
    assert aud(rows * 3) == paid


def test_corrections_after_payment_and_duplicate_import():
    right = posting("d", "dividend", "AUD", 3, 100, withheld=20)
    cash = posting("p", "payment", "AUD", 4, 80, settles="d")
    revised = replace(right, revision=2, known_at=at(5), withheld=15)
    extra = posting("x", "payment", "AUD", 6, 5, settles="d")
    rows = [extra, right, cash, revised]
    assert aud(rows, 4) == aud([right, cash], 4)
    assert aud(rows, 5).pending_dividends == 5
    assert aud(rows + rows, 6).settled == 85
    late_old = replace(right, known_at=at(9))
    assert aud([cash, extra, revised, late_old]) == aud(rows)
    corrected_cash = replace(cash, revision=2, known_at=at(7), amount=70)
    assert aud(rows + [corrected_cash], 6) == aud(rows)
    assert aud(rows + [corrected_cash]).pending_dividends == 10
    with pytest.raises(ValueError, match="Conflicting"):
        aud(rows + [replace(right, amount=99)])
    with pytest.raises(ValueError, match="identity"):
        aud(rows + [replace(revised, currency="USD", revision=3)])
    with pytest.raises(ValueError, match="exceeds"):
        aud(rows + [replace(extra, key="different-key")])


def test_non_netting_overspend_and_stale_inventory():
    buy = posting("buy", "trade", "AUD", 4, -800, fee="1.20")
    sale = posting("sale", "trade", "AUD", 4, 920, fee="1.40")
    mark = marked("AUD", 4, 200)
    rows = [posting("deposit", "flow", "AUD", 3, 700), buy, sale]
    w = aud(rows, marks=[mark])
    assert w.available == Fraction(-10120, 100)
    assert w.payable == Fraction(80120, 100)
    assert w.receivable == Fraction(91860, 100)
    assert w.fees == Fraction(260, 100)
    with pytest.raises(ValueError, match="holdings"):
        aud(rows, marks=[marked("AUD", 3, 500)])
    with pytest.raises(ValueError, match="Ambiguous"):
        aud(rows, marks=[mark, replace(mark, value=201)])


@pytest.mark.parametrize("change", [
    {"at": at(3)}, {"currency": "USD"}, {"amount": -75}, {"amount": 76}, {"settles": "bad"},
])
def test_reject_wrong_payment(change):
    claim = posting("d", "dividend", "AUD", 4, 75)
    cash = posting("p", "payment", "AUD", 5, 75, settles="d")
    with pytest.raises(ValueError, match="Payment"):
        aud([claim, replace(cash, **change)])


def test_fx_observability_and_late_receipts():
    def run(quotes):
        return statement([posting("d", "flow", "HKD", 4, 100, received=5)],
                         as_of=at(8), base="AUD", fixings=quotes)

    q = Fixing(currency="HKD", base="AUD", rate=".20", at=at(3), known_at=at(3))
    late = replace(q, at=at(4), rate=".199", known_at=at(6))
    final = replace(q, at=at(5), rate=".194", known_at=at(5))
    result = run([q, final, late, replace(q, known_at=at(9), rate=".25")])
    assert result.external_flows == 20 and result.nav == Fraction(194, 10)
    assert result.wallets["HKD"].settled == 100 and result.wallets["HKD"].fixing == final
    with pytest.raises(ValueError, match="contemporaneous"):
        run([late, final])
    with pytest.raises(ValueError, match="eligible"):
        run([replace(q, base="USD")])
    with pytest.raises(ValueError, match="Ambiguous"):
        run([q, replace(q, rate=".21")])
    with pytest.raises(ValueError, match="ordered"):
        result.gain_since(result)


def test_conservation_under_permutations_and_low_ambient_precision():
    rng = Random(17)
    claims, cash = [], []
    expected = Fraction(0)
    for i in range(100):
        cents = rng.randint(-10000, 10000) or 1
        fee = rng.randint(0, 10)
        claims.append(posting(f"t{i}", "trade", "AUD", 3, Decimal(cents)/100, fee=Decimal(fee)/100))
        if cents != fee:
            cash.append(posting(f"p{i}", "payment", "AUD", 4, Decimal(cents-fee)/100, settles=f"t{i}"))
        expected += Fraction(cents - fee, 100)
    rows = [*cash, *claims, *cash]
    marks = [marked("AUD", 3, 0)]
    with localcontext() as ctx:
        ctx.prec = 3
        for _ in range(3):
            rng.shuffle(rows)
            before, after = [aud(rows, d, marks) for d in (3, 4)]
            assert before.nav == after.nav == expected
            assert after.available == after.settled == expected


@pytest.mark.parametrize("change", [
    {"amount": .1}, {"amount": "-0.0000000000001"}, {"amount": "NaN"}, {"amount": False},
    {"revision": 0}, {"amount": 2, "withheld": 3}, {"known_at": at(1)}, {"due_at": at(1)},
    {"currency": "AUD/USD"}, {"kind": "payment"}, {"fee": ".01"}, {"kind": "tax"},
])
def test_reject_unsupported_postings(change):
    with pytest.raises(ValueError):
        replace(posting("d", "dividend", "AUD", 3, 1), **change)


def test_gain_requires_the_same_stream_and_accounts_for_cash_corrections():
    flow = posting("principal", "flow", "AUD", 1, 100)
    updated = replace(flow, revision=2, known_at=at(3), amount=120)
    before = statement([flow], base="AUD", as_of=at(2))
    after = statement([flow, updated], base="AUD", as_of=at(3))
    assert after.nav == 120 and after.gain_since(before) == 0
    with pytest.raises(ValueError, match="history"):
        statement([], base="AUD", as_of=at(4)).gain_since(before)
    with pytest.raises(ValueError, match="history"):
        statement([flow], base="AUD", as_of=at(4)).gain_since(after)


def test_gain_replays_holdings_even_with_no_cash_postings():
    old = marked("USD", 3, 100)
    newer = marked("USD", 5, 105)
    opening = statement([], as_of=at(3), base="USD", marks=[old, newer])
    assert opening.marks == frozenset([old])
    for incomplete in [[], [newer], [replace(old, value=90), newer]]:
        with pytest.raises(ValueError, match="history"):
            statement([], as_of=at(5), base="USD", marks=incomplete).gain_since(opening)
    closing = statement([], as_of=at(5), base="USD", marks=[newer, old, old])
    assert closing.gain_since(opening) == 5


def test_gain_refuses_altered_historical_fx_and_allows_late_vintages():
    deposit = posting("principal", "flow", "AUD", 1, 100)
    first = Fixing(currency="AUD", base="USD", at=at(1), known_at=at(1), rate=".6")
    last = replace(first, at=at(3), known_at=at(3), rate=".7")
    start = statement([deposit], as_of=at(1), base="USD", fixings=[first])
    altered = statement([deposit], as_of=at(3), base="USD", fixings=[replace(first, rate=".2"), last])
    assert altered.external_flows == 20
    with pytest.raises(ValueError, match="history"):
        altered.gain_since(start)
    late = replace(first, known_at=at(2), rate=".2")
    end = statement([deposit], as_of=at(3), base="USD", fixings=[last, late, first])
    assert end.external_flows == 60 and end.gain_since(start) == 10


def test_backdated_addition_and_overwritten_revision_cannot_change_an_earlier_prefix():
    right = posting("div", "dividend", "USD", 1, 25)
    update = replace(right, revision=2, known_at=at(3), amount=30)
    start = statement([right], as_of=at(2), base="USD")
    extra = posting("late", "dividend", "USD", 1, 50)
    for changed in [[right, extra], [update], [replace(right, amount=10), update]]:
        with pytest.raises(ValueError, match="history"):
            statement(changed, as_of=at(3), base="USD").gain_since(start)
    delayed = replace(extra, known_at=at(3))
    end = statement([update, delayed, right], as_of=at(3), base="USD")
    assert end.gain_since(start) == 55
