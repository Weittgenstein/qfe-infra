from dataclasses import replace
from queue import Queue

import pandas as pd
import pytest

from qfe_infra.data import HistoricCSVDataHandler, HistoricCSVDataHandlerHFT


def test_first_bar_not_published_until_update_and_no_extra_market_at_eof(make_config):
    queue = Queue()
    feed = HistoricCSVDataHandler(queue, make_config())
    assert feed.get_latest_bars("AAPL") == []
    assert queue.empty()
    timestamps = []
    while feed.update_bars():
        timestamps.append(queue.get_nowait().datetime)
    assert len(timestamps) == 3 and len(set(timestamps)) == 3
    assert queue.empty()
    assert feed.update_bars() is False
    assert queue.empty()


def test_intersection_and_strict_alignment(make_config):
    config = make_config(symbols=("AAPL", "MSFT"))
    path = config.csv_dir / "MSFT.csv"
    frame = pd.read_csv(path).drop(index=1)
    frame.to_csv(path, index=False)
    feed = HistoricCSVDataHandler(Queue(), config)
    stamps = []
    while feed.update_bars():
        stamps.append(feed.current_datetime)
        assert feed.get_latest_bar_datetime("AAPL") == feed.get_latest_bar_datetime("MSFT")
    assert stamps == [pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2024-01-03", tz="UTC")]
    with pytest.raises(ValueError, match="identical"):
        HistoricCSVDataHandler(Queue(), replace(config, alignment="strict"))


@pytest.mark.parametrize("bad", ["duplicate", "missing", "negative", "ohlc", "nan"])
def test_bad_data_fails_explicitly(make_config, bad):
    config = make_config()
    path = config.csv_dir / "AAPL.csv"
    frame = pd.read_csv(path)
    if bad == "duplicate":
        frame.loc[1, "datetime"] = frame.loc[0, "datetime"]
    elif bad == "missing":
        frame = frame.drop(columns="open")
    elif bad == "negative":
        frame.loc[0, "volume"] = -1
    elif bad == "ohlc":
        frame.loc[0, "high"] = 1
    else:
        frame.loc[0, "close"] = float("nan")
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError):
        HistoricCSVDataHandler(Queue(), config)


def test_hft_named_columns_and_timezone_normalization(make_config):
    config = make_config()
    path = config.csv_dir / "AAPL.csv"
    frame = pd.read_csv(path).drop(columns="adj_close").rename(columns={"datetime": "timestamp"})
    frame["timestamp"] = pd.date_range("2024-01-01 11:00", periods=3, tz="Australia/Sydney").astype(str)
    frame["vw_av_price"] = frame.close
    frame["num_trans"] = 15
    frame = frame[["timestamp", "volume", "vw_av_price", "open", "close", "high", "low", "num_trans"]]
    frame.to_csv(path, index=False)
    feed = HistoricCSVDataHandlerHFT(Queue(), config)
    feed.update_bars()
    assert feed.current_datetime == pd.Timestamp("2024-01-01", tz="UTC")
    assert feed.get_latest_bar_value("AAPL", "open") == 100
    bar = feed.get_latest_bar("AAPL")
    bar[1]["close"] = 999
    assert feed.get_latest_bar_value("AAPL", "close") == 100


def test_insufficient_warmup_or_empty_range(make_config):
    config = make_config()
    with pytest.raises(ValueError, match="warmup"):
        HistoricCSVDataHandler(Queue(), replace(config, start_date="2024-01-02", warmup_bars=2))
    with pytest.raises(ValueError, match="no trading"):
        HistoricCSVDataHandler(Queue(), replace(config, start_date="2030-01-01"))


def test_sorting_does_not_depend_on_csv_row_order(make_config):
    config = make_config()
    path = config.csv_dir / "AAPL.csv"
    pd.read_csv(path).iloc[::-1].to_csv(path, index=False)
    feed = HistoricCSVDataHandler(Queue(), config)
    feed.update_bars()
    assert feed.get_latest_bar_value("AAPL", "close") == 100

