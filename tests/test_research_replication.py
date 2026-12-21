"""Recheck the offline controls without loading any historical files."""
import pytest

pytest.importorskip("scipy")
pytest.importorskip("statsmodels")

from examples import replication


def test_independent_controls():
    claims = replication.claims()
    assert claims["call"] == pytest.approx(10.4505835722, abs=1e-9)
    assert claims["weight"] == pytest.approx(.6)
    macro = replication.macro()
    assert macro["posterior_mass"] > .999
    assert macro["hank_impact"] == pytest.approx(-.00007458, abs=1e-8)
    assert macro["path_error"] < 1e-8
