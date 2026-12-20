import json

import pandas as pd
import pytest

from qfe_infra.datasets.export import export_snapshot
from qfe_infra.universe import MarketPanel, UniverseChange

DAYS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]


def write_bars(root, symbol, dates=DAYS, prices=100, volume=10):
    pd.DataFrame(dict(datetime=dates, open=prices, high=prices, low=prices,
                      close=prices, volume=volume)).to_csv(root / f"{symbol}.csv", index=False)


def test_union_keeps_pre_ipo_and_missing_dates(tmp_path):
    write_bars(tmp_path, "A", DAYS[:2] + DAYS[3:])
    write_bars(tmp_path, "B", DAYS[2:], volume=[20, 0, 20])
    panel = MarketPanel.from_csv(tmp_path, ["A", "B"], min_history=2)
    assert len(panel.sessions) == 5
    assert panel.eligible_symbols(DAYS[1]) == ("A",)
    assert not panel.cross_section(DAYS[1]).loc["B", "member"]
    gap = panel.cross_section(DAYS[2]).loc["A"]
    assert gap.member and not gap.observed and not gap.eligible and pd.isna(gap.close)
    after = panel.cross_section(DAYS[3])
    assert pd.isna(after.loc["A", "returns"])
    assert after.loc["B", "observed"] and not after.loc["B", "tradable"]
    assert panel.eligible_symbols(DAYS[3]) == ()
    assert panel.eligible_symbols(DAYS[4]) == ("A", "B")


def test_effective_and_known_dates_and_suspension(tmp_path):
    write_bars(tmp_path, "A")
    write_bars(tmp_path, "B")
    changes = [
        UniverseChange("A", DAYS[1], DAYS[0], member=True),
        UniverseChange("B", DAYS[0], DAYS[2], member=True),
        UniverseChange("A", DAYS[2], DAYS[2], suspended=True),
        UniverseChange("A", DAYS[3], DAYS[3], suspended=False),
        UniverseChange("A", DAYS[4], DAYS[3], member=False),
    ]
    panel = MarketPanel.from_csv(tmp_path, ["A", "B"], changes=reversed(changes))
    assert [panel.eligible_symbols(day) for day in DAYS] == [
        (), ("A",), ("B",), ("A", "B"), ("B",)]
    assert panel.cross_section(DAYS[2]).loc["A", "member"]
    assert panel.cross_section(DAYS[-1]).loc["A", "tradable"]


def test_late_older_state_does_not_override_newer_event(tmp_path):
    write_bars(tmp_path, "A")
    changes = [UniverseChange("A", DAYS[0], DAYS[-1], member=True),
               UniverseChange("A", DAYS[1], DAYS[1], member=False)]
    panel = MarketPanel.from_csv(tmp_path, ["A"], changes=changes)
    assert not panel.history("member", as_of=DAYS[-1]).any().any()


def test_future_prices_and_changes_do_not_rewrite_history(tmp_path):
    write_bars(tmp_path, "A")
    changes = [UniverseChange("A", DAYS[0], DAYS[0], member=True)]
    before = MarketPanel.from_csv(tmp_path, ["A"], changes=changes)
    write_bars(tmp_path, "A", prices=[100, 100, 100, 2, 999])
    changes.append(UniverseChange("A", DAYS[1], DAYS[3], member=False))
    after = MarketPanel.from_csv(tmp_path, ["A"], changes=changes)
    for day in DAYS[:3]:
        pd.testing.assert_frame_equal(before.cross_section(day), after.cross_section(day))
    history = after.history("close", as_of=DAYS[2])
    assert len(history) == 3
    history.iloc[0, 0] = -1
    assert after.cross_section(DAYS[0]).loc["A", "close"] == 100
    assert after.eligible_symbols(DAYS[3]) == ()


def test_snapshot_shared_gap_actions_and_hash(tmp_path):
    class Store:
        def query(self, **kwargs):
            return {"A": [(pd.Timestamp(day).date(), price, price, price, price, 10, "id",
                           "America/New_York", "USD", cash, split)
                          for day, price, cash, split in [
                              (DAYS[0], 100, None, None), (DAYS[1], 49, 2, 2),
                              (DAYS[3], 51, None, None)]]}

    path = export_snapshot(Store(), tmp_path, vendor="TEST", exchange="XNAS", tickers=["A"],
                           start=pd.Timestamp(DAYS[0]).date(), end=pd.Timestamp(DAYS[-1]).date(),
                           include_actions=True)
    panel = MarketPanel.from_snapshot(path)
    assert len(panel.sessions) == 5
    assert panel.cross_section(DAYS[1]).loc["A", "returns"] == 0
    assert not panel.cross_section(DAYS[2]).loc["A", "observed"]
    assert pd.isna(panel.cross_section(DAYS[3]).loc["A", "returns"])
    assert not panel.eligible_symbols(DAYS[-1])
    manifest = path / "manifest.json"
    data = json.loads(manifest.read_text())
    data["files"]["A.csv"]["sha256"] = "changed"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        MarketPanel.from_snapshot(path)


def test_explicit_empty_pool_and_invalid_inputs(tmp_path):
    write_bars(tmp_path, "A")
    panel = MarketPanel.from_csv(tmp_path, ["A"], changes=[])
    assert not panel.eligible_symbols(DAYS[0])
    with pytest.raises(ValueError, match="Unknown session"):
        panel.cross_section("2024-01-06")
    with pytest.raises(ValueError, match="outside"):
        MarketPanel.from_csv(tmp_path, ["A"], sessions=DAYS[1:])
    with pytest.raises(ValueError, match="strictly increasing"):
        MarketPanel.from_csv(tmp_path, ["A"], sessions=DAYS[::-1])
    with pytest.raises(ValueError, match="min_history"):
        MarketPanel.from_csv(tmp_path, ["A"], min_history=0)
    with pytest.raises(ValueError, match="midnight"):
        UniverseChange("A", DAYS[0], DAYS[0] + " 13:00", member=True)
    change = UniverseChange("A", DAYS[0], DAYS[0], member=True)
    with pytest.raises(ValueError, match="Duplicate"):
        MarketPanel.from_csv(tmp_path, ["A"], changes=[change, change])
    with pytest.raises(ValueError, match="Unknown universe"):
        MarketPanel.from_csv(tmp_path, ["A"], changes=[UniverseChange("B", DAYS[0], DAYS[0], member=True)])


def test_long_panel_matches_slices_and_preserves_missing_rows(tmp_path):
    write_bars(tmp_path, "B", DAYS[1:], prices=30)
    write_bars(tmp_path, "A", prices=[100, 101, 102, 103, 104])
    panel = MarketPanel.from_csv(tmp_path, ["B", "A"])
    long = panel.to_long(as_of=DAYS[1])
    assert list(long.index.names) == ["datetime", "symbol"]
    assert long.shape[0] == 4 and pd.isna(long.iloc[0].close)
    pd.testing.assert_frame_equal(long.loc[panel.sessions[1]], panel.cross_section(DAYS[1]))
    assert panel.to_long(as_of=DAYS[1], eligible_only=True).close.tolist() == [100, 30, 101]
    assert panel.to_long(as_of="2024-01-01").empty
