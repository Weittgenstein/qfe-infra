import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from qfe_infra.learning import execution as ex


def test_forecasts_and_catch_up_before_the_deadline():
    twap, vwap = ex.schedule(np.ones(4)), ex.schedule(ex.FORECAST)
    np.testing.assert_array_equal(twap[:, 12, 1], [3, 6, 9, 12])
    np.testing.assert_array_equal(vwap[:, 12, 1], [2, 6, 10, 12])
    assert tuple(twap[1, 10]) == (0, 4)
    for schedule in (twap, vwap):
        assert (schedule[:, :, 1] <= np.arange(13)).all()
        for path in ex.scenarios(111, 8):
            _, tape = ex.execute(path, schedule, "base")
            assert max(row["arrival_ns"] for row in tape if row["requested"]) <= 70
            assert sum(row["filled"] for row in tape)+tape[-1]["remaining"] == 12


@pytest.mark.parametrize("scenario", ["base", "impact", "latency"])
def test_fill_and_shortfall_against_two_level_reference(scenario):
    delays, depth = ex.STRESS[scenario]
    paths = ex.scenarios(150, 16)
    policy = ex.train(paths)
    for path in ex.scenarios(160, 24):
        metrics, rows = ex.execute(path, policy, scenario)
        mid = 100
        spending = left = 0
        for (a, b, u, v, d), row in zip(path, rows, strict=True):
            venue = row["route"]
            near = (a, b)[venue]
            taken = (u, v)[venue] if delays else 0
            fill = min(row["requested"], max(0, near+1-taken))
            first = min(fill, max(0, near-taken))
            assert row["filled"] == fill
            spending += (mid+venue+2)*fill + depth*(fill-first)
            left += fill
            mid += d
        assert metrics["unfilled"] == 12-left
        assert metrics["shortfall"] == spending+(12-left)*mid-1200
        assert metrics["objective"] == metrics["shortfall"]+8*metrics["unfilled"]


def test_one_unfilled_parent_and_decisions_have_no_future_signal():
    policy = ex.schedule(ex.FORECAST)
    path = [[1, 1, 2, 2, 1] for _ in range(4)]
    summary, records = ex.execute(path, policy, "latency")
    assert summary["filled"] == summary["completed"] == summary["fees"] == 0
    assert summary["opportunity"] == 48 and summary["objective"] == 144
    path[2] = [5, 5, 1, 0, -1]
    _, changed = ex.execute(path, policy, "latency")
    assert changed[:2] == records[:2]
    assert changed[2]["requested"] == records[2]["requested"]


def test_learn_wait_or_route_at_last_period():
    paths = ex.scenarios(170, 48)
    pi = ex.train(paths)
    for left in range(13):
        def loss(venue, size):
            total = 0
            for path in paths:
                offer = path[-1][venue]
                fill = min(size, offer+1)
                total += (2+venue)*fill + 2*(fill > offer) + (8+path[-1][-1])*(left-fill)
            return total
        assert loss(*pi[-1, left]) == min(loss(venue, n) for venue in (0, 1) for n in range(left+1))


def test_invalid_parent_inputs():
    for weights in ([1, 2], [1, 2, 0, 1], [1, 2, np.nan, 1]):
        with pytest.raises(ValueError):
            ex.schedule(weights)
    with pytest.raises(ValueError):
        ex.train([])
    bad = ex.schedule(ex.FORECAST)
    bad[0, 12, 1] = 13
    with pytest.raises(ValueError):
        ex.execute(ex.scenarios(171, 1)[0], bad, "base")


def test_joint_cli_paired_paths(tmp_path):
    cmd = [sys.executable, "examples/learning_execution.py", "--output-dir", tmp_path]
    output = Path(subprocess.check_output(cmd, text=True).strip())
    report = json.loads(output.read_text())
    for task, table, fields in [("execution", "orders", ["near_a", "near_b", "rival_a", "rival_b", "delta"]),
                                ("making", "quotes", ["side", "size", "reach", "shock"])]:
        rows = pd.read_csv(output.with_name(task+"_"+table+".csv"))
        assert len(rows) == 3*5*64*4
        assert (rows.groupby(["path", "step"])[fields].nunique() == 1).all().all()
        assert len(report[task]["by_seed"]) == 15
        assert report[task]["test_seed"] not in report[task]["train_seeds"]
