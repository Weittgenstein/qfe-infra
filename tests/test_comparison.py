import json
import re
from dataclasses import replace

import pandas as pd
import pytest

from qfe_infra.comparison import run_comparison, save_comparison
from qfe_infra.universe import UniverseChange


@pytest.fixture
def config(make_config):
    config = make_config(symbols=("A", "B"), opens=(11, 10, 10), closes=(11, 10, 12),
                         alignment="union", start_date="2024-01-02", initial_capital=1000,
                         minimum_commission=0, commission_per_share=0)
    make_config(symbols=("B",), opens=(10, 10, 10), closes=(10, 10, 9))
    return config


def test_hand_calculated_same_session_comparison(config):
    study = run_comparison(config, weights={"REV_1": 1}, k=1, frequency="daily")
    assert study.strategy.positions.A.tolist() == [0, 0, 100]
    assert study.benchmark.positions.A.tolist() == [0, 0, 50]
    assert study.benchmark.positions.B.tolist() == [0, 0, 50]
    assert study.daily.strategy.tolist() == pytest.approx([0, .2])
    assert study.daily.benchmark.tolist() == pytest.approx([0, .05])
    assert study.relative["excess_return"] == pytest.approx(.15)
    assert study.relative["tracking_error"] == pytest.approx(.15 * (252 / 2)**.5)
    assert study.relative["information_ratio"] == pytest.approx((252 / 2)**.5)
    assert study.strategy.metadata["config"] == study.benchmark.metadata["config"]
    assert study.summary.loc["strategy", "observations"] == 2


def test_equal_when_k_covers_universe_with_costs(config):
    cfg = replace(config, slippage_bps=10, minimum_commission=2)
    study = run_comparison(cfg, weights={"REV_1": 1}, k=2, cash_reserve=.1)
    pd.testing.assert_frame_equal(study.strategy.equity, study.benchmark.equity)
    assert study.relative == dict(excess_return=0, tracking_error=0, information_ratio=None)
    assert study.summary.total_commission.tolist() == [4, 4]
    assert study.summary.slippage.tolist() == pytest.approx([.9, .9])


def test_benchmark_uses_membership_even_without_scores(config):
    changes = [UniverseChange("A", "2024-01-01", "2024-01-01", member=True)]
    study = run_comparison(replace(config, universe_changes=changes), weights={"REV_1": 1},
                           k=1, max_weight=.6)
    assert study.strategy.fills.empty
    assert study.benchmark.positions.A.iloc[-1] == 60
    assert study.benchmark.positions.B.eq(0).all()
    assert pd.isna(study.summary.loc["strategy", "sharpe_ratio"])


def test_last_close_cannot_rewrite_earlier_signals(config):
    first = run_comparison(config, weights={"REV_1": 1}, k=1)
    path = config.csv_dir / "A.csv"
    bars = pd.read_csv(path)
    bars.loc[2, ["close", "high"]] = [100, 101]
    bars.to_csv(path, index=False)
    second = run_comparison(config, weights={"REV_1": 1}, k=1)
    pd.testing.assert_frame_equal(first.strategy.signals, second.strategy.signals)
    pd.testing.assert_frame_equal(first.strategy.fills, second.strategy.fills)
    assert first.daily.strategy.iloc[-1] != second.daily.strategy.iloc[-1]


def test_one_session_is_flat_and_risk_is_undefined(config):
    study = run_comparison(replace(config, end_date=config.start_date), weights={"REV_1": 1}, k=1)
    assert study.relative == dict(excess_return=0, tracking_error=None, information_ratio=None)
    assert study.summary.annual_volatility.isna().all()
    assert study.strategy.orders.status.tolist() == ["CANCELLED"]


def test_offline_report_ledgers_and_repeat_export(config, tmp_path):
    study = run_comparison(config, weights={"REV_1": 1}, k=1, frequency="daily")
    folder = save_comparison(study, tmp_path, source="<demo>")
    again = save_comparison(study, tmp_path, source="<demo>")
    assert folder != again
    page = (folder / "report.html").read_text(encoding="utf-8")
    assert "&lt;demo&gt;" in page and "<demo>" not in page
    assert page.count("<svg ") == 3 and "15.00" in page
    assert "https://" not in page
    links = re.findall('href="([^"]+)"', page)
    assert len(links) >= 18 and all((folder / link).is_file() for link in links)
    settings = json.loads((folder / "settings.json").read_text())
    assert settings["relative"]["excess_return"] == pytest.approx(.15)
    assert settings["scoring"]["weights"] == {"REV_1": 1}
    assert settings["panel"]["sources"]["A"]["sha256"]
    for name in ("strategy", "benchmark"):
        audit = pd.read_csv(folder / name / "audit.csv")
        equity = pd.read_csv(folder / name / "equity.csv")
        assert audit.total.tolist() == pytest.approx(equity.total.tolist()[1:])
        assert (folder / name / "order_updates.csv").is_file()
    inputs = pd.read_csv(folder / "inputs.csv")
    assert {"REV_1", "score", "target", "eligible", "benchmark"} <= set(inputs.columns)
    assert (folder / "daily.csv").read_bytes() == (again / "daily.csv").read_bytes()


def test_flat_single_day_report(config, tmp_path):
    cfg = replace(config, end_date=config.start_date, max_turnover=0)
    study = run_comparison(cfg, weights={"REV_1": 1}, k=1)
    folder = save_comparison(study, tmp_path, source="synthetic")
    page = (folder / "report.html").read_text(encoding="utf-8")
    assert "信息比率 —" in page and "nan" not in page.lower()
    assert json.loads((folder / "settings.json").read_text())["relative"]["tracking_error"] is None
