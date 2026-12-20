from datetime import date

import pytest

from qfe_infra import Backtest, BacktestConfig
from qfe_infra.datasets.history import Fact, SecurityHistory
from qfe_infra.universe import MarketPanel
from qfe_infra.fundamentals import Statement, attach_statements


def fact(field, value, effective=2, known=1, uid="ID1"):
    stamp = f"2024-01-{known:02}T18:00Z"
    return Fact(uid, field, value, date(2024, 1, effective), stamp, stamp, "test", str(known))


def test_rename_exit_and_reuse():
    h = SecurityHistory([fact("ticker", "OLD"), fact("member", True), fact("ticker", "NEW", 3),
                         fact("delisting", None, 4, 4), fact("delisting", 0, 4, 5),
                         fact("ticker", "OLD", 3, uid="ID2")])
    assert h.as_of("2024-01-02")["ID1"]["ticker"] == "OLD"
    assert h.as_of("2024-01-03")["ID2"]["ticker"] == "OLD"
    assert h.as_of("2024-01-04")["ID1"]["member"]
    assert h.as_of("2024-01-05")["ID1"]["delisting"] is None
    assert h.as_of("2024-01-06")["ID1"]["delisting"] == 0
    assert [c.member for c in h.changes()] == [True, False]


def test_history_rejects_conflict():
    with pytest.raises(ValueError):
        SecurityHistory([fact("member", True), fact("member", False)])
    with pytest.raises(ValueError):
        SecurityHistory([fact("ticker", "A"), fact("ticker", "A", uid="ID2")]).as_of("2024-01-02")


def test_raw_share_basis_and_future_revision(tmp_path):
    (tmp_path / "ID1.csv").write_text(
        "datetime,open,high,low,close,volume,div_cash,split_factor\n"
        "2024-01-02,10,10,10,10,100,0,1\n2024-01-03,5,5,5,5,100,0,2\n"
        "2024-01-04,5,5,5,5,100,0,1\n")
    h = SecurityHistory([fact("member", True), fact("shares", 100), fact("shares", 120, known=3),
                         fact("industry", "X"), fact("industry", "Y", known=3)])
    panel = MarketPanel.from_csv(tmp_path, ["ID1"], changes=list(h.changes()))
    t = "2024-01-01T00:00Z"
    s = Statement("ID1", "A", 2023, 4, date(2023, 12, 31), t, t, equity=100)
    frame = h.enrich(attach_statements(panel, [s]).panel).to_long(as_of="2024-01-04")
    assert list(frame.market_cap) == [1000, 1000, 1200]
    assert list(frame.price_to_book) == [10, 10, 12]
    assert list(frame.industry) == ["X", "X", "Y"]


@pytest.mark.parametrize("disclosure,expected_fills", [(2, 0), (3, 1)])
def test_exit_on_entry_session_respects_open_boundary(tmp_path, disclosure, expected_fills):
    (tmp_path / "ID1.csv").write_text(
        "datetime,open,high,low,close,volume\n"
        "2024-01-02,10,10,10,10,100\n2024-01-03,10,10,10,10,100\n"
        "2024-01-04,10,10,10,10,100\n")
    history = SecurityHistory([fact("member", True), fact("delisting", None, 3, disclosure)])
    config = BacktestConfig(tmp_path, ("ID1",), alignment="union", universe_changes=tuple(history.changes()))
    assert len(Backtest(config).simulate_trading().fills) == expected_fills
