from datetime import date
from hashlib import sha256
import json

import pytest

from qfe_infra.datasets.providers.sec import fiscal_year, shares
from qfe_infra.datasets.providers.public import archive, read_archive

START = date(2023, 1, 1)
ENDS = [date(2023, m, d) for m, d in [(3, 31), (6, 30), (9, 30), (12, 31)]]


def sample(path, wrong=False):
    rows = []
    for i, (total, filed) in enumerate([(10, "2023-04-15"), (25, "2023-07-15"),
                                          (45, "2023-10-15"), (70, "2024-01-15")]):
        rows.append(dict(fy=2023, fp=["Q1", "Q2", "Q3", "FY"][i], start=str(START),
                         accn=str(i), val=total, end=str(ENDS[i]), filed=filed,
                         form="10-K" if i == 3 else "10-Q"))
    rows.append(dict(rows[1], start="2023-04-01", val=14 if wrong else 15))
    rows.append(dict(rows[0], form="10-Q/A", filed="2024-02-02", accn="A", val=11))
    facts = {"us-gaap": {"NetIncomeLoss": {"units": {"USD": rows, "EUR": [dict(rows[0], val=1)]}}},
             "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [rows[0]]}}}}
    raw = json.dumps(dict(cik=1, facts=facts)).encode()
    (path / "response.json").write_bytes(raw)
    (path / "manifest.json").write_text(json.dumps(dict(provider="sec", sha256=sha256(raw).hexdigest())))


def test_fiscal_versions(tmp_path):
    sample(tmp_path)
    rows, trace = fiscal_year(tmp_path, "ID", 2023, START, ENDS)
    assert [s.net_income for s in rows] == [10, 15, 20, 25, 11]
    assert rows[-1].quarter == 1 and trace[-1]["form"] == "10-Q/A"
    assert trace[3]["prior"] == ["0", "1", "2"]
    assert next(shares(tmp_path, "ID")).revision == "0"
    sample(tmp_path, wrong=True)
    with pytest.raises(ValueError, match="reconcile"):
        fiscal_year(tmp_path, "ID", 2023, START, ENDS)


def test_unavailable_quarter_not_in_residual(tmp_path):
    sample(tmp_path)
    times = {k: "2023-01-01T00:00Z" for k in "0123A"}
    times["2"] = "2024-01-30T00:00Z"
    rows, _ = fiscal_year(tmp_path, "ID", 2023, START, ENDS, available=times)
    assert next(s for s in rows if s.quarter == 4).net_income is None


def test_no_secret_on_network_error(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "example test@invalid")
    def fail(*args):
        raise OSError("test@invalid")
    monkeypatch.setattr("qfe_infra.datasets.providers.public.build_opener", fail)
    with pytest.raises(RuntimeError) as exc:
        archive(tmp_path, "sec", {"cik": "1"})
    assert "test@" not in str(exc.value) and not list(tmp_path.iterdir())
    sample(tmp_path)
    (tmp_path / "response.json").write_text("{}")
    with pytest.raises(ValueError):
        read_archive(tmp_path, "sec")
