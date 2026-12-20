from datetime import date
from decimal import Decimal
from hashlib import sha256
import json

import pyarrow.parquet as pq
import pytest

from examples import tiingo_history as history
from qfe_infra.datasets.export import export_snapshot
from qfe_infra.datasets.tiingo_pipeline import ingest_tiingo


class Store:
    def __init__(self):
        self.rows = []

    def ingest(self, *, bars, **kwargs):
        self.rows.extend((*b.values(), "batch", "America/New_York", "USD", b.div_cash, b.split_factor)
                         for b in bars)
        return dict(batch_id="batch")

    def query(self, **kwargs):
        return {"SYN": self.rows}


def fixture(root, ratio=1):
    store = Store()
    first, last = date(2024, 1, 2), date(2024, 1, 3)

    class Feed:
        def fetch(self, ticker, start=None, end=None):
            if start is None:
                return b'{"ticker":"SYN","exchangeCode":"NASDAQ"}'
            row = dict(date=str(start), open=10, high=11, low=9, close="10.000000000001",
                       volume=500, divCash=0.25, splitFactor=1 if start == first else ratio)
            return json.dumps([row]).encode()

    for day in (first, last):
        ingest_tiingo(Feed(), store, ticker="SYN", start=day, end=day, archive_root=root/str(day))
    return export_snapshot(store, root, vendor="TIINGO", exchange="XNAS", tickers=["SYN"],
                           start=first, end=last, include_actions=True), [root/str(first), root/str(last)]


def test_archives_joined_by_day_with_exact_decimal_actions(tmp_path):
    snapshot, roots = fixture(tmp_path)
    report = history.audit(snapshot, roots[::-1], tmp_path/"out")
    data = json.loads(report.read_text())
    table = report.with_name("reviewed.parquet")
    assert data["parquet_sha256"] == sha256(table.read_bytes()).hexdigest()
    assert data["symbols"] == ["SYN"] and data["dividends"] == data["reviewed_rows"] == 2
    bars = pq.read_table(table).to_pylist()
    assert bars[0]["session"] == date(2024, 1, 2)
    assert bars[1]["close"] == Decimal("10.000000000001") and bars[1]["div_cash"] == Decimal(".25")
    with pytest.raises(ValueError, match="missing response"):
        history.audit(snapshot, roots[:1], tmp_path/"missing")
    assert not (tmp_path/"missing").exists()


@pytest.mark.parametrize("ratio", [1.324, 2, 1])
def test_unconfirmed_or_missing_split_quarantines_entire_symbol(tmp_path, monkeypatch, ratio):
    snapshot, roots = fixture(tmp_path, ratio)
    key = ("SYN", date(2024, 1, 3))
    if ratio == 1:
        monkeypatch.setitem(history.SPLITS, key, 2)
    report = history.audit(snapshot, roots, tmp_path/"out")
    data = json.loads(report.read_text())
    assert data["input_rows"] == 2 and "SYN" in data["held_for_review"]
    assert not pq.read_table(report.with_name("reviewed.parquet")).num_rows
    if ratio == 2:
        monkeypatch.setitem(history.SPLITS, key, 2)
        report = history.audit(snapshot, roots, tmp_path/"out")
        assert json.loads(report.read_text())["reviewed_rows"] == 2


@pytest.mark.parametrize("fault", ["digest", "actions", "price", "venue"])
def test_reject_source_corruption_before_writing(tmp_path, fault):
    snapshot, roots = fixture(tmp_path)
    manifest = next(roots[0].glob("*/manifest.json"))
    meta = json.loads(manifest.read_text())
    if fault == "actions":
        meta["corporate_actions"] = []
    elif fault == "venue":
        meta["exchange"] = "XNYS"
    else:
        path = manifest.with_name("prices.json")
        path.write_bytes(path.read_bytes().replace(b"10.000000000001", b"10.000000000002"))
        if fault == "price":
            meta["files"][path.name] = sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="response|snapshot differs"):
        history.audit(snapshot, roots, tmp_path/"out")
    assert not (tmp_path/"out").exists()
