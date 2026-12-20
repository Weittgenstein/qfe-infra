"""Hand-calculated research balances, without either execution implementation."""
from datetime import date
from decimal import Decimal, localcontext
import json

import pytest

from qfe_infra.datasets.export import export_snapshot
from qfe_infra.datasets.history import Fact, SecurityHistory
from qfe_infra.paper.reference import ReferenceDay, reference


def day(n):
    return date(2024, 1, n)


def snapshot(tmp_path, quotes):
    pytest.importorskip("exchange_calendars")

    class Source:
        def query(self, **kwargs):
            data = {}
            for symbol, observations in quotes.items():
                rows = []
                for i, row in enumerate(observations, 2):
                    if row is None:
                        continue
                    opening, close, volume, dividend, split = row
                    a, b = Decimal(opening), Decimal(close)
                    rows.append((day(i), a, max(a, b), min(a, b), b, volume, "id",
                                 "America/New_York", "USD", dividend, split))
                data[symbol] = rows
            return data

    return export_snapshot(Source(), tmp_path, vendor="FIXTURE", exchange="XNAS",
                           tickers=quotes, start=day(2), end=day(5), include_actions=True)


def fact(symbol, field, value, effective=2, known=1):
    stamp = f"{day(known)}T21:00Z"
    return Fact(symbol, field, value, day(effective), stamp, stamp, "fixture", str(known))


UNCHANGED = (10, 10, 100, 0, 1)


def test_prior_dividends_splits_open_cancel_retry_and_terminal_order(tmp_path):
    source = snapshot(tmp_path, {
        "CCC": [(10, 10, 0, 0, 1)]*3+[UNCHANGED],
        "BBB": [UNCHANGED, (5, 5, 100, 0, 2), (4, 5, 100, 0, 1), (5, 6, 100, ".07", 1)],
        "AAA": [UNCHANGED, ("10.123456789123", 11, 0, 3, 1),
                (5, 6, 100, ".31", 2), (12, 13, 100, ".03", ".5")],
    })
    with localcontext(prec=4):
        result = reference(source)
    a = (("AAA", 7),)
    ab = (("AAA", 7), ("BBB", 7))
    fee = Decimal("1.01")
    assert result == (
        ReferenceDay(day(2), (), Decimal(100000), Decimal(0), Decimal(100000), Decimal(0), (), ab),
        ReferenceDay(day(3), a, Decimal("99928.125802476139"), fee, Decimal("100005.125802476139"),
                     Decimal(0), (("AAA", 7, Decimal("10.123456789123"), fee),), (("BBB", 7),)),
        ReferenceDay(day(4), (("AAA", 14), ("BBB", 7)), Decimal("99901.285802476139"),
                     Decimal("2.02"), Decimal("100020.285802476139"), Decimal("2.17"),
                     (("BBB", 7, Decimal(4), fee),), ()),
        ReferenceDay(day(5), ab, Decimal("99902.195802476139"), Decimal("2.02"),
                     Decimal("100035.195802476139"), Decimal(".91"), (), (("CCC", 7),)),
    )


def test_membership_rechecked_at_open_no_forced_exit_or_backward_revision(tmp_path):
    path = snapshot(tmp_path, {"ZZZ": [UNCHANGED]*4, "AAA": [UNCHANGED]*4})
    facts = [
        fact("AAA", "ticker", "AAA"), fact("ZZZ", "ticker", "ZZZ"),
        fact("AAA", "member", True), fact("AAA", "member", False, 3),
        fact("ZZZ", "member", True, 3), fact("ZZZ", "member", False, 5),
    ]
    prior = reference(path, quantity=60, history=SecurityHistory(facts))
    revised = reference(path, quantity=60, history=SecurityHistory(
        facts+[fact("AAA", "member", True, 3, 4)]))
    assert prior[:3] == revised[:3]
    assert revised[0].orders == (("AAA", 60),)
    assert not revised[1].fills and revised[1].orders == (("ZZZ", 60),)
    assert revised[2].fills == (("ZZZ", 60, Decimal(10), Decimal("1.20")),)
    assert revised[-1].positions == (("ZZZ", 60),)
    assert not prior[-1].orders and revised[-1].orders == (("AAA", 60),)


def test_reject_missing_or_tampered_snapshot(tmp_path):
    partial = snapshot(tmp_path, {"AAA": [UNCHANGED, None, UNCHANGED, UNCHANGED]})
    with pytest.raises(ValueError, match="complete calendar"):
        reference(partial)
    path = snapshot(tmp_path, {"AAA": [UNCHANGED]*4})
    csv_path = path / "AAA.csv"
    csv_path.write_bytes(csv_path.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="checksum"):
        reference(path)
    manifest = path / "manifest.json"
    info = json.loads(manifest.read_text())
    info["format_version"] = 1
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="raw USD v2"):
        reference(path)


def test_unsupported_limits_and_events_raise(tmp_path):
    path = snapshot(tmp_path, {"AAA": [UNCHANGED]*4})
    for q in [0, -1, True, 3.5]:
        with pytest.raises(ValueError, match="positive integer"):
            reference(path, quantity=q)
    with pytest.raises(ValueError, match="Unfunded close"):
        reference(path, quantity=10_000)
    for field, value in [("delisting", None), ("suspended", True), ("ticker", "NEW")]:
        h = SecurityHistory([fact("AAA", "ticker", "AAA"), fact("AAA", "member", True),
                             fact("AAA", field, value, 4)])
        with pytest.raises(ValueError, match="fixed identities"):
            reference(path, history=h)
    fractional = snapshot(tmp_path, {"AAA": [UNCHANGED]*3+[(20, 20, 100, 0, "0.5")]})
    with pytest.raises(ValueError, match="fractional shares"):
        reference(fractional)
    gap = snapshot(tmp_path, {"AAA": [UNCHANGED, (20000, 20000, 1, 0, 1), UNCHANGED, UNCHANGED]})
    with pytest.raises(ValueError, match="Unfunded opening"):
        reference(gap)
