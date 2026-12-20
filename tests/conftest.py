import shutil
import subprocess
import sys

import pandas as pd
import pytest

from qfe_infra import BacktestConfig


@pytest.fixture
def make_config(tmp_path):
    def make(opens=(100, 101, 102), closes=None, symbols=("AAPL",), dates=None, **kwargs):
        closes = opens if closes is None else closes
        dates = pd.date_range("2024-01-01", periods=len(opens), tz="UTC") if dates is None else dates
        for symbol in symbols:
            pd.DataFrame({
                "datetime": dates, "open": opens,
                "high": [max(o, c) + 1 for o, c in zip(opens, closes)],
                "low": [min(o, c) - 1 for o, c in zip(opens, closes)],
                "close": closes, "adj_close": closes, "volume": [10000] * len(opens),
            }).to_csv(tmp_path / f"{symbol}.csv", index=False)
        return BacktestConfig(tmp_path, symbols, **kwargs)
    return make


@pytest.fixture(scope="session")
def replay_library(tmp_path_factory):
    if sys.platform != "linux" or not all(shutil.which(tool) for tool in ("cmake", "c++")):
        pytest.skip("Optional Linux CMake and C++20 toolchain required")
    build = tmp_path_factory.mktemp("replay")
    subprocess.run(["cmake", "-S", "native", "-B", build, "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", build, "--parallel", "2"], check=True)
    subprocess.run(["ctest", "--test-dir", build, "--output-on-failure"], check=True)
    return build / "libqfe_replay.so"
