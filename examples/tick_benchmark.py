"""Time one synthetic multi-venue tick session, checking every sequence decision."""
import argparse
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
import platform
import resource
import shlex
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import pandas as pd

from qfe_infra.reports import save_tables
from qfe_infra.ticks import NativeScanner, Status, TICK_DTYPE, scan


def fixture(blocks):
    """Each 128-message channel cycle contains one duplicate and one missing increment."""
    i = np.arange(blocks * 16 * 128, dtype=np.int64)
    step = i // 16
    offset = step % 128
    rows = np.empty(len(i), dtype=TICK_DTYPE)
    rows["venue"] = i % 2
    rows["channel"] = i % 16 // 2
    rows["sequence"] = 1 + step - ((offset >= 16) & (offset < 64))
    rows["receive_ns"] = 1_700_000_000_000_000_000 + (i // 4) * 100
    rows["exchange_ns"] = rows["receive_ns"] - 6 - i % 13
    rows["snapshot"] = (offset == 0) | (offset == 66)
    expected = np.full(len(i), Status.APPLY, dtype=np.uint8)
    expected[(offset == 0) | (offset == 66)] = Status.SNAPSHOT
    expected[offset == 16] = Status.STALE
    expected[offset == 64] = Status.GAP
    expected[offset == 65] = Status.WAIT
    return rows, expected


def _worker(folder, library, mmap, repeats):
    run = scan if library is None else NativeScanner(library).scan
    rows = np.load(folder/"ticks.npy", mmap_mode="r" if mmap else None, allow_pickle=False)
    expected = np.load(folder/"expected.npy", allow_pickle=False)
    timings = []
    for index in range(-2, repeats):
        start = perf_counter_ns()
        actual = run(rows)
        elapsed = perf_counter_ns() - start
        if not np.array_equal(actual, expected):
            raise ArithmeticError("Sequence mismatch at row " + str(np.flatnonzero(actual != expected)[0]))
        if index >= 0:
            timings.append(elapsed)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak = rss if sys.platform == "darwin" else rss * 1024
    (folder/"measurement.json").write_text(json.dumps(dict(peak_rss_bytes=peak, batch_ns=timings)))


def _build(library):
    info = dict(library_sha256=sha256(library.read_bytes()).hexdigest())
    commands = library.parent/"compile_commands.json"
    if commands.is_file():
        for entry in json.loads(commands.read_text()):
            if Path(entry["file"]).name == "ticks.cpp":
                command = shlex.split(entry["command"])
                info["compiler"] = Path(command[0]).name
                info["flags"] = [arg for arg in command if arg.startswith("-") and arg not in ("-o", "-c")]
    return info


def benchmark(library, blocks, repeats):
    rows, expected = fixture(blocks)
    summary = dict(kind="synthetic", schema="ticks.v1", blocks=blocks, events=len(rows),
                   venues=2, channels_per_venue=8, repeats=repeats, warmups=2,
                   input_bytes=rows.nbytes, output_bytes=expected.nbytes,
                   input_sha256=sha256(rows).hexdigest(), status_sha256=sha256(expected).hexdigest(),
                   counts={s.name: int(np.sum(expected == s)) for s in Status},
                   python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
                   cpu=platform.processor() or platform.machine(), measurements={})
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                summary["cpu"] = line.partition(":")[2].strip()
                break
    if library:
        summary["build"] = _build(library)
    timings = {}
    with TemporaryDirectory(prefix="tick-study-") as name:
        folder = Path(name)
        np.save(folder/"ticks.npy", rows, allow_pickle=False)
        np.save(folder/"expected.npy", expected, allow_pickle=False)
        for backend in (["python", "native"] if library else ["python"]):
            for storage in ("array", "mmap"):
                native = library if backend == "native" else None
                proc = get_context("spawn").Process(target=_worker, args=(folder, native, storage == "mmap", repeats))
                proc.start()
                proc.join()
                if proc.exitcode:
                    raise RuntimeError(f"{backend} {storage} benchmark failed")
                measure = json.loads((folder/"measurement.json").read_text())
                key = f"{backend}_{storage}"
                timings[key] = measure.pop("batch_ns")
                p50, p95, p99 = np.percentile(timings[key], [50, 95, 99])
                summary["measurements"][key] = dict(**measure, p50_ns=p50, p95_ns=p95, p99_ns=p99,
                                                     events_per_second=len(rows)*1e9/p50)
    frame = pd.DataFrame(timings).rename_axis("repeat")
    return summary, dict(batch_ns=frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, help="Optional trusted release library")
    parser.add_argument("--blocks", type=int, default=32, help="2,048 events per block")
    parser.add_argument("--repeats", type=int, default=101)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ticks"))
    args = parser.parse_args()
    if args.blocks < 1 or args.repeats < 3:
        parser.error("Expected at least one block and three repeats")
    try:
        summary, tables = benchmark(args.native, args.blocks, args.repeats)
        print((save_tables(args.output_dir, summary, tables)/"summary.json").resolve())
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
