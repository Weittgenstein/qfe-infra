import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from qfe_infra.ticks import NativeScanner, SequenceTracker, Status, Tick, TICK_DTYPE, pack, scan


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    if sys.platform != "linux" or not all(shutil.which(tool) for tool in ("cmake", "c++")):
        pytest.skip("Optional Linux CMake and C++20 toolchain required")
    build = tmp_path_factory.mktemp("ticks")
    for args in (["cmake", "-S", "native", "-B", build, "-DCMAKE_BUILD_TYPE=Release"],
                 ["cmake", "--build", build], ["ctest", "--test-dir", build, "--output-on-failure"]):
        subprocess.run(args, check=True)
    return build/"libqfe_ticks.so"


def headers():
    return [
        Tick(0, 0, 8, 10, 15),             # no snapshot
        Tick(1, 0, 8, 9, 15, True),       # independent venue
        Tick(0, 0, 8, 10, 15, True),      # snapshot covers all pending messages
        Tick(0, 0, 9, 11, 15),
        Tick(0, 0, 9, 11, 15, True),      # duplicate snapshot
        Tick(0, 0, 11, 14, 16),           # skipped 10
        Tick(0, 1, 21, 1, 16, True),      # independent channel
        Tick(0, 0, 12, 14, 16),           # a fresh increment cannot cure the gap
        Tick(0, 0, 10, 12, 17),           # late packet
        Tick(0, 0, 11, 14, 17, True),     # snapshot older than 12
        Tick(0, 0, 12, 15, 18, True),
        Tick(0, 0, 13, 17, 18),
        Tick(1, 0, 9, 10, 18),
        Tick(0, 1, 30, 2, 18, True),      # full refresh can skip intervening increments
    ]


def test_receive_ties_domains_and_recovery():
    tracker = SequenceTracker()
    expected = [Status.WAIT, Status.SNAPSHOT, Status.SNAPSHOT, Status.APPLY, Status.STALE,
                Status.GAP, Status.SNAPSHOT, Status.WAIT, Status.STALE, Status.STALE,
                Status.SNAPSHOT, Status.APPLY, Status.APPLY, Status.SNAPSHOT]
    assert [tracker.update(h) for h in headers()] == expected
    rows = pack(iter(headers()))
    assert rows.dtype == TICK_DTYPE and rows.itemsize == 33
    np.testing.assert_array_equal(scan(rows), expected)
    for n in range(len(rows)):
        np.testing.assert_array_equal(scan(rows[:n]), expected[:n])


@pytest.mark.parametrize("field,bad", [
    ("venue", -1), ("channel", 2**32), ("venue", 1.), ("channel", False), ("sequence", -1),
    ("sequence", 2**63), ("exchange_ns", -1), ("exchange_ns", 8), ("receive_ns", 2**63),
    ("snapshot", 1), ("receive_ns", float("nan")),
])
def test_invalid_header(field, bad):
    values = dict(venue=1, channel=0, sequence=1, exchange_ns=5, receive_ns=7)
    values[field] = bad
    with pytest.raises(ValueError):
        Tick(**values)


def test_invalid_time_does_not_commit_tracker_state():
    tracker = SequenceTracker()
    assert tracker.update(Tick(0, 0, 3, 3, 4, True)) == Status.SNAPSHOT
    with pytest.raises(ValueError, match="exchange"):
        tracker.update(Tick(0, 0, 4, 2, 9))
    with pytest.raises(ValueError, match="Receive"):
        tracker.update(Tick(1, 1, 9, 1, 3))
    assert tracker.update(Tick(0, 0, 4, 3, 4)) == Status.APPLY
    with pytest.raises(TypeError):
        pack([(1, 0, 1, 1, 1, True)])
    with pytest.raises(TypeError):
        tracker.update(None)


def test_native_scanner_prefers_qfe_and_accepts_legacy_v1(library, monkeypatch):
    import ctypes
    from types import SimpleNamespace

    rows = pack(headers())
    old_path = library.with_name("libquant_ticks.so")
    for path in (library, old_path):
        scanner = NativeScanner(path)
        assert scanner._scan.__name__ == "qfe_ticks_scan_v1"
        np.testing.assert_array_equal(scanner.scan(rows), scan(rows))

    # Present only the original symbol, backed by the real compatibility library.
    legacy = SimpleNamespace(quant_ticks_scan_v1=ctypes.CDLL(str(old_path)).quant_ticks_scan_v1)
    monkeypatch.setattr(ctypes, "CDLL", lambda name: legacy)
    np.testing.assert_array_equal(NativeScanner(old_path).scan(rows), scan(rows))


def test_randomized_native_differential_and_mmap(library, tmp_path):
    native = NativeScanner(library)
    rng = np.random.default_rng(1901)
    data = headers()
    high = np.zeros((3, 8), dtype=np.int64)
    for i in range(20000):
        v, c = map(int, rng.integers([3, 8]))
        high[v, c] += rng.choice([0, 1, 1, 1, 1, 2])
        seq = int(max(0, high[v, c] - (rng.random() < .03)*4))
        data.append(Tick(v, c, seq, 100+i, 110+i, bool(rng.random() < .2)))
    limit = 2**63-1
    for seq in (limit-1, limit, limit):
        data.append(Tick(2**32-1, 2**32-1, seq, limit, limit, seq == limit-1))
    np.save(tmp_path/"test.npy", pack(data), allow_pickle=False)
    rows = np.load(tmp_path/"test.npy", allow_pickle=False, mmap_mode="r")
    reference = scan(rows)
    assert set(reference) == set(Status)
    assert list(reference[-3:]) == [Status.SNAPSHOT, Status.APPLY, Status.STALE]
    for n in [0, 1, 13, 4096, len(data), len(data)]:
        result = native.scan(rows[:n])
        assert result.dtype == np.uint8 and result.flags.owndata
        np.testing.assert_array_equal(result, reference[:n])


@pytest.mark.parametrize("index,key,value", [
    (3, "sequence", -1), (5, "receive_ns", 15-1), (10, "exchange_ns", 13),
    (1, "exchange_ns", -1), (2, "snapshot", 2), (13, "exchange_ns", 19),
])
def test_invalid_batch_differential(library, index, key, value):
    rows = pack(headers())
    rows[key][index] = value
    for run in [scan, NativeScanner(library).scan]:
        with pytest.raises(ValueError, match=f"Invalid tick at row {index}$"):
            run(rows)


def test_strict_input_buffers(library):
    x = pack(headers())
    for run in [scan, NativeScanner(library).scan]:
        for bad in [[], x.reshape((2, 7)), x[::2], x.view(np.uint8), x.astype(TICK_DTYPE.newbyteorder(">"))]:
            with pytest.raises(ValueError, match="contiguous"):
                run(bad)


@pytest.mark.parametrize("backend", ["python", "native"])
def test_benchmark_reports_fixed_inputs(backend, request, tmp_path):
    args = [sys.executable, "examples/tick_benchmark.py", "--output-dir", tmp_path,
            "--blocks", "1", "--repeats", "3"]
    if backend == "native":
        args += ["--native", request.getfixturevalue("library")]
    report = Path(subprocess.check_output(args, text=True).strip())
    meta = json.loads(report.read_text())
    assert meta["events"] == 2048
    assert meta["counts"] == dict(SNAPSHOT=32, APPLY=1968, GAP=16, WAIT=16, STALE=16)
    assert ("build" in meta) == (backend == "native")
    assert len(meta["measurements"]) == (4 if backend == "native" else 2)
    for stats in meta["measurements"].values():
        assert 0 < stats["p50_ns"] <= stats["p95_ns"] <= stats["p99_ns"]
        assert stats["peak_rss_bytes"] > 0 and stats["events_per_second"] > 0
    assert len((report.parent/"batch_ns.csv").read_text().splitlines()) == 4
