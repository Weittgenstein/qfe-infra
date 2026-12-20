from hashlib import sha256
import json

import pandas as pd
import pytest

from examples import taq_spreads
from qfe_infra.microstructure.spreads import CLOSE, OPEN, from_archive, study


def _trade(when, price="101", symbol="A", **change):
    return dict(dict(Symbol=symbol, sip=when, participant=when, Trade_Price=price, Trade_Volume=".5",
                     Source_of_Trade="C", Sale_Condition="   I", Trade_Stop_Stock_Indicator="N",
                     Trade_Correction_Indicator="00", Exchange="N", Trade_Id="1"), **change)


def _quote(when, bid="99", ask="101", symbol="A", **change):
    return dict(dict(Symbol=symbol, sip=when, participant=when, Best_Bid_Price=bid, Best_Offer_Price=ask,
                     Best_Bid_Size="100", Best_Offer_Size="50", Best_Bid_Quote_Condition="R",
                     Best_Offer_Quote_Condition="R", Quote_Cancel_Correction="", Security_Status_Indicator=" "),
                **change)


def _table(*rows):
    df = pd.DataFrame(rows)
    df["row"] = df.index + 1
    df["Sequence_Number"] = df.row.astype(str)
    return df


T = OPEN + pd.Timedelta(minutes=20)
S = pd.Timedelta(seconds=1)
NS = pd.Timedelta(nanoseconds=1)


def test_exact_boundaries_sign_common_endpoints_and_subcent_prices():
    trades = _table(_trade(T), _trade(T, "99.999999"), _trade(T, "100"), _trade(T, symbol="B"))
    quotes = _table(_quote(T-NS, "94", "96"), _quote(T-NS), _quote(T, "97", "98"),
                    _quote(T+60*S, "100", "102"), _quote(T+300*S, "99.5", "101.5"),
                    _quote(T+300*S+NS, "90", "95"), _quote(T-NS, symbol="B"))
    stats, symbols, audit = study(trades, quotes)
    assert audit.reason.tolist() == ["included", "included", "midpoint", "stale_mark"]
    assert list(audit.prior_row) == [2, 2, 2, 7]
    assert list(audit.mark_row) == [5, 5, 5, 7]
    assert audit.sign.iloc[:2].tolist() == [1, -1]
    assert audit.loc[0, ["quoted_bp", "effective_bp", "realized_bp", "impact_bp"]].tolist() == [
        200, 200, 100, 100]
    assert audit.realized_bp.iloc[1] == pytest.approx(100.0002)
    assert audit.effective_bp.iloc[1] == pytest.approx(.0002)
    assert stats["common_one"]["trade_mean"]["realized_bp"] == pytest.approx(100.0001)
    assert stats["common_five"]["rows"] == stats["five_minutes_fresh_1s"]["rows"] == 2
    assert symbols.loc["B", "included"] == 0 and pd.isna(symbols.loc["B", "impact_bp"])
    assert stats["immediate"]["absolute_effective_bp"] == pytest.approx(100.00005)
    # A post-horizon revision cannot affect the report.
    quotes.loc[5, "Best_Bid_Price"] = "9999"
    pd.testing.assert_frame_equal(study(trades, quotes)[2], audit)


@pytest.mark.parametrize("change", [
    {"Best_Bid_Price": "101"}, {"Best_Bid_Price": "102"}, {"Best_Bid_Size": "0"},
    {"Best_Offer_Quote_Condition": "Y"}, {"participant": T}, {"Security_Status_Indicator": "H"},
])
def test_no_fallback_past_invalid_quote(change):
    quotes = _table(_quote(T-S), _quote(T-NS, **change), _quote(T+300*S))
    stats, _, rows = study(_table(_trade(T)), quotes)
    assert rows.reason.iloc[0] == "bad_prior"
    assert stats["immediate"] is None and stats["five_minutes"]["trade_mean"] is None


def test_cancellation_pair_is_audited_ex_post_and_not_scored():
    t = _table(_trade(T, Trade_Correction_Indicator="08"), _trade(T, Sale_Condition=" O  "),
               _trade(T, participant=T+NS), _trade(T, Trade_Volume="0"),
               _trade(CLOSE-300*S), _trade(CLOSE), _trade(CLOSE+S, Trade_Correction_Indicator="10"))
    q = _table(_quote(T-S), _quote(CLOSE-301*S), _quote(CLOSE))
    stats, _, audit = study(t, q)
    assert stats["cancellations"] == 1
    assert audit.reason.tolist() == ["correction", "sale_condition", "trade_clock", "nonpositive",
                                     "close", "outside", "correction"]
    assert audit.mark_row.iloc[4:].isna().all()
    with pytest.raises(ValueError, match="unmatched"):
        study(t.iloc[:-1], q)


def test_prior_open_cutoff_and_staleness():
    t = _table(_trade(OPEN), _trade(T))
    q = _table(_quote(OPEN-NS), _quote(T-60*S), _quote(T+300*S, Best_Offer_Size="0"))
    stats, _, rows = study(t, q)
    assert list(rows.reason) == ["bad_prior", "bad_mark"]
    q.loc[1, ["sip", "participant"]] = T-60*S-NS
    assert study(t, q)[2].reason.iloc[1] == "stale_prior"
    assert stats["immediate"]["rows"] == 1


def test_archive_integrity_and_recomputed_pair(tmp_path, capsys):
    t = _table(_trade(T))
    q = _table(_quote(T-NS), _quote(T+300*S))
    pairs = pd.DataFrame(dict(Symbol=t.Symbol, trade_row=t.row, trade_utc=t.sip,
                              quote_utc=q.sip[:1], quote_row=pd.Series([1], dtype="Int64"),
                              correction=t.Trade_Correction_Indicator))
    info = dict(date="20260701", zone="America/New_York", trade_rows=1, quote_rows=2, paired_groups=["A"])
    for name, table in (("trades", t), ("nbbo", q), ("pairs", pairs)):
        raw = table.to_parquet(index=False)
        (tmp_path / f"{name}.parquet").write_bytes(raw)
        info[f"{name}_sha256"] = sha256(raw).hexdigest()
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps(info))
    taq_spreads.main([str(tmp_path), "--output", str(tmp_path / "out")])
    assert capsys.readouterr().out.strip().endswith("summary.json")
    pairs.loc[0, "quote_row"] = 2
    raw = pairs.to_parquet(index=False)
    (tmp_path / "pairs.parquet").write_bytes(raw)
    with pytest.raises(ValueError, match="checksum"):
        from_archive(tmp_path)
    info["pairs_sha256"] = sha256(raw).hexdigest()
    summary.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Prior NBBO"):
        from_archive(tmp_path)
