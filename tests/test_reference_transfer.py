from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("linearmodels")
pytest.importorskip("arch")

from examples.reference_transfer import export, read_feed, fund
from qfe_infra.economics import empirical_validation
from qfe_infra.datasets.macro import vintage


def test_substitute_provider_respects_delayed_releases(tmp_path):
    data, _ = empirical_validation.synthetic_archive()
    path = tmp_path/"alternative"
    export(data, path)
    with pytest.raises(ValueError, match="receipt"):
        read_feed(path, as_of=data[0].known)
    delayed, digest = read_feed(path, as_of=data[0].ingested)
    assert len(digest) == 64
    assert not vintage(delayed, data[0].known)
    for initial, revised in zip(data[::2], data[1::2], strict=True):
        key = (initial.series, initial.period)
        assert vintage(delayed, revised.known)[key].value == initial.value
        assert vintage(delayed, revised.known+pd.Timedelta(days=1))[key].value == revised.value
    export([replace(data[0], unit="percent q/q")], tmp_path/"units")
    with pytest.raises(ValueError, match="unit"):
        read_feed(tmp_path/"units", as_of=data[0].ingested)


def test_transfer_wage_map_and_funded_surplus():
    flat, strong = fund(0.), fund(100*(1.01**4-1))
    assert strong["income"] == pytest.approx(20.2)
    assert strong["weight"] > flat["weight"] > 0.
    w = strong["weight"]
    np.testing.assert_allclose(strong["surplus"],
        [10+shock*w+wage for shock in (-10, 14) for wage in (15.15, 25.25)])
    with pytest.raises(ValueError):
        fund(-100)
