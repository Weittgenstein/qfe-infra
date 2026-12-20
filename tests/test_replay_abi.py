"""Native boundary and buffer checks independent of account behavior."""
from dataclasses import replace
from hashlib import sha256
import subprocess

import numpy as np
import pytest

from qfe_infra import BacktestConfig
from qfe_infra._replay_abi import Inputs, NativeReplay


@pytest.fixture
def inputs(tmp_path):
    price = np.full((3, 2), 100.)
    ratio = np.ones(price.shape, dtype=np.int64)
    return Inputs(BacktestConfig(tmp_path, ("X", "Y")), np.arange(3, dtype=np.int64),
                  price, price.copy(), np.zeros_like(ratio), ratio.copy(), ratio, ratio.copy(),
                  np.zeros((2, 3, 2), dtype=np.int64))


def test_explicit_library_and_mismatch(replay_library, inputs, tmp_path):
    replay = NativeReplay(replay_library)
    assert replay.sha256 == sha256(replay_library.read_bytes()).hexdigest()
    inputs.open.flags.writeable = False
    replay.validate(inputs)
    with pytest.raises(FileNotFoundError):
        NativeReplay(tmp_path / "absent.so")
    with pytest.raises(ValueError, match="Missing.*ABI"):
        NativeReplay(replay_library.with_name("libqfe_ticks.so"))
    wrong = tmp_path / "wrong.so"
    subprocess.run(["c++", "-shared", "-fPIC", "-x", "c++", "-", "-o", wrong], check=True,
                   input=b'extern "C" unsigned qfe_replay_abi() { return 42; }')
    with pytest.raises(ValueError, match="Unsupported.*ABI"):
        NativeReplay(wrong)


@pytest.mark.parametrize("field,bad", [
    ("times", np.arange(2)), ("close", np.zeros((3, 2), dtype=np.float32)),
    ("numerator", np.ones((3, 4), dtype=np.int64)[:, ::2]),
    ("dividend_units", np.ndarray((3, 2), dtype=np.int64, buffer=bytearray(49), offset=1)),
    ("quantities", np.zeros((1, 3, 0), dtype=np.int64)),
    ("quantities", np.zeros((2, 3), dtype=np.int64)),
])
def test_reject_before_call(inputs, field, bad):
    with pytest.raises(ValueError):
        replace(inputs, **{field: bad}).layout()


def test_invalid_values(replay_library, inputs):
    replay = NativeReplay(replay_library)
    for name, value in (("open", np.nan), ("close", np.inf), ("times", 0),
                        ("denominator", 0), ("quantities", -(2**63))):
        array = getattr(inputs, name).copy()
        array.flat[-1] = value
        with pytest.raises(ValueError):
            replay.validate(replace(inputs, **{name: array}))


def test_masked_quotes_cannot_be_reinterpreted_as_observations(inputs):
    with pytest.raises(ValueError, match="open"):
        replace(inputs, open=np.ma.array(inputs.open, mask=True)).layout()


def test_binary_identity_survives_in_place_rebuild(replay_library, tmp_path, inputs):
    from concurrent.futures import ThreadPoolExecutor

    path = tmp_path / "current.so"
    # A harmless ELF trailer gives this build its own fresh digest.
    path.write_bytes(replay_library.read_bytes() + b"build-1")
    with ThreadPoolExecutor(max_workers=4) as pool:
        copies = list(pool.map(NativeReplay, [path] * 10))
    original = copies[0]
    assert all(wrapper._library is original._library for wrapper in copies)
    path.write_bytes(replay_library.read_bytes() + b"build-2")
    rebuilt = NativeReplay(path)
    assert original.sha256 != rebuilt.sha256
    assert original._library is not rebuilt._library
    original.validate(inputs)
    rebuilt.validate(inputs)
