"""Two synthetic statement conventions. Run with an installed QFE Infra build."""
from decimal import Decimal

from qfe_infra.accounts.settlement import Fixing, Holdings, Posting, statement


def at(day):
    return f"2025-03-{day:02}T21:00Z"


def posting(key, kind, currency, day, amount, *, received=None, **terms):
    return Posting(key=key, kind=kind, currency=currency, at=at(day),
                   known_at=at(day if received is None else received), amount=amount, **terms)


def marked(currency, day, value):
    return Holdings(currency=currency, value=value, at=at(day), known_at=at(day))


def australia():
    # The first lot earns the dividend. The second purchase is already
    # reflected in the holdings mark, two sessions before its cash debit.
    entries = [
        posting("deposit", "flow", "AUD", 3, 12000),
        posting("prior", "trade", "AUD", 3, -4000),
        posting("prior-debit", "payment", "AUD", 3, -4000, settles="prior"),
        posting("new", "trade", "AUD", 4, -2100, fee=3, due_at=at(6)),
        posting("distribution", "dividend", "AUD", 4, 100, withheld=15, due_at=at(7)),
        posting("displayed-credit", "memo", "AUD", 4, 19),
        posting("debit", "payment", "AUD", 6, -2103, settles="new"),
        posting("credit", "payment", "AUD", 7, 85, settles="distribution", received=10),
    ]
    marks = [marked("AUD", 3, 4000), marked("AUD", 4, 6150)]
    start, before, due, paid = [statement(entries, as_of=at(day), base="AUD", marks=marks)
                                for day in (3, 4, 7, 10)]
    assert before.nav == due.nav == paid.nav == 12132
    assert before.wallets["AUD"].available == due.wallets["AUD"].settled == 5897
    assert due.wallets["AUD"].pending_dividends == 85
    assert paid.wallets["AUD"].available == 5982
    return paid.gain_since(start)


def hong_kong_and_us():
    # USD legs settle the following session. HKD legs settle one session later.
    entries = [
        posting("usd", "flow", "USD", 3, 2000),
        posting("hkd", "flow", "HKD", 3, 8000),
        posting("additional", "flow", "HKD", 4, 100),
        posting("hk-stock", "trade", "HKD", 4, -3000, fee=10, due_at=at(6)),
        posting("us-stock", "trade", "USD", 4, -500, fee=1, due_at=at(5)),
        posting("hk-debit", "payment", "HKD", 6, -3010, settles="hk-stock"),
        posting("us-debit", "payment", "USD", 5, -501, settles="us-stock"),
    ]
    marks = [marked("HKD", 4, 3200), marked("USD", 4, 540)]
    quotes = [Fixing(currency="HKD", base="USD", rate=rate, at=at(day), known_at=at(day))
              for day, rate in [(3, ".125"), (4, ".12"), (7, ".13")]]
    start, before, partial, paid, end = [
        statement(entries, as_of=at(day), base="USD", marks=marks, fixings=quotes)
        for day in range(3, 8)
    ]
    assert before.nav == partial.nav == paid.nav == Decimal("3033.8")
    assert partial.wallets["USD"].payable == 0 and partial.wallets["HKD"].payable == 3010
    assert end.external_flows - start.external_flows == 12
    assert end.nav == Decimal("3116.70")
    return end.gain_since(start)


if __name__ == "__main__":
    print(f"Net gain in AUD {australia():,.2f}")
    print(f"Net gain in USD {hong_kong_and_us():,.2f}")
