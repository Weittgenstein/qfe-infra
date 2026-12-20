from hashlib import sha256
import math
import os
from pathlib import Path
import struct
import subprocess

import pytest

from qfe_infra import isolated


SOURCE = "def factor(x):\n    return -(x[-1] / x[0] - 1.0)"
ROWS = ((2., 4., 6.), (8., 4., 2.))


@pytest.fixture(scope="module")
def sandbox():
    """Probe the runtime independently. A broken worker must fail, not skip."""
    if not Path(isolated._BWRAP).is_file():
        pytest.skip("bubblewrap not installed")
    try:
        command = isolated._command()[:-1]
    except OSError:
        pytest.skip("Unsupported namespace host")
    probe = subprocess.run([*command, "-c", "pass"], cwd="/", env={}, timeout=5,
                           capture_output=True, start_new_session=True)
    if probe.returncode and any(reason in probe.stderr for reason in
                                [b"Operation not permitted", b"No permissions", b"Permission denied"]):
        pytest.skip("Host disallows the required namespaces")
    assert probe.returncode == 0
    return command


def test_namespace_hides_host_data_and_network_interfaces(sandbox, tmp_path):
    marker = tmp_path / "public-control"
    marker.write_bytes(b"local")
    # A fixed trusted test probe, distinct from the arithmetic grammar and normal entry point.
    probe = """
import errno, os, runpy, socket, sys
assert os.getpid() == 2
assert 'PRIVATE_MARKER' not in os.environ
assert not os.path.exists(sys.argv[1])
assert sorted(os.listdir('/')) == ['lib', 'lib64', 'usr', 'worker.py']
assert os.statvfs('/').f_flag & os.ST_RDONLY
assert os.statvfs('/worker.py').f_flag & os.ST_RDONLY
assert {name for _, name in socket.if_nameindex()} == {'lo'}
runpy.run_path('/worker.py')['_confine']()
assert not os.environ
try:
    socket.socket()
except OSError as exc:
    assert exc.errno == errno.EMFILE
else:
    raise AssertionError('socket available')
print('isolated')
"""
    result = subprocess.run([*sandbox, "-c", probe, str(marker)], cwd="/", env={"PRIVATE_MARKER": "control"},
                            start_new_session=True, capture_output=True, timeout=5)
    assert (result.returncode, result.stdout) == (0, b"isolated\n")
    assert marker.read_bytes() == b"local"


def test_scalar_operations_and_receipt(sandbox):
    result = isolated.execute(SOURCE, ROWS)
    assert result["values"] == [-2., .75]
    assert result["isolated"] and result["status"] == "ok"
    assert result["source_sha256"] == sha256(SOURCE.encode()).hexdigest()
    assert result["input_bytes"] == len(SOURCE) + 6 + 6*8
    assert result["output_bytes"] == 3 + 2*8 and result["elapsed_ms"] >= 0
    assert isolated.execute("def factor(x): return (x[-3]+2)*+x[1]/x[-1]", ROWS)["values"] == [
        16/6, 20.]


def test_full_batch_and_work_budget(sandbox):
    row = tuple(float(n) for n in range(1, 65))
    result = isolated.execute(SOURCE, (row,)*12_000)
    assert result["values"] == [-63.] * 12_000
    assert result["output_bytes"] == isolated.MAX_REPLY
    term = "+".join(["x[0]"]*22)
    code = f"def factor(x): return ({term})+({term})"
    assert isolated.execute(code, ROWS)["values"] == [88., 352.]
    assert isolated.execute(code, (row,)*12_000)["status"] == "resource_limit"


@pytest.mark.parametrize("code", [
    "import math\ndef factor(x): return 0", "def factor(x): return open('private-control')",
    "def factor(x): return socket()", "def factor(x): return x.__class__",
    "def factor(x): return x[1:]", "def factor(x): return x[1+0]",
    "def factor(x): return x[True]", "def factor(x): return x[-x[0]]",
    "def factor(x): return [x[0]]", "def factor(x): return x[0]**2",
    "def factor(x): return x[-1] if True else 1",
    "def factor(x): return True", "def factor(x): return y[0]",
    "def factor(x): a = 0; return a", "def factor(x=42): return 1",
    "def factor(x: float): return 0", "@run\ndef factor(x): return 0",
    "def factor(x): return 0\ndef factor(x): return 1",
])
def test_only_one_numeric_expression_is_permitted(sandbox, code):
    result = isolated.execute(code, ROWS)
    assert result["status"] == "forbidden" and result["isolated"]
    assert "values" not in result and "private-control" not in str(result)


@pytest.mark.parametrize("expr,error", [
    ("x[3]", "out_of_bounds"), ("x[-4]", "out_of_bounds"),
    ("1 / (x[0] - 8)", "arithmetic_error"), ("x[-1] * 1e308", "arithmetic_error"),
    ("1 / 1e999", "arithmetic_error"), ("x[1", "invalid_source"),
    ("-" * 50 + "1", "resource_limit"),
])
def test_failure_never_returns_partial_values(sandbox, expr, error):
    result = isolated.execute("def factor(x): return " + expr, ROWS)
    assert result["isolated"] and result["status"] == error and "values" not in result


def test_no_fallback_or_private_diagnostics(monkeypatch, tmp_path):
    monkeypatch.setattr(isolated, "_BWRAP", str(tmp_path / "missing"))
    result = isolated.execute(SOURCE, ROWS)
    assert result["status"] == "isolation_unavailable" and not result["isolated"]
    assert str(tmp_path) not in str(result) and "values" not in result


def test_reject_input_before_launch(monkeypatch):
    monkeypatch.setattr(isolated, "_command", lambda: pytest.fail("unexpected launch"))
    for rows in ([], (), ((),), ((1,), (1, 2)), ((True,),), ((math.nan,),), ((math.inf,),),
                 ((-1.,),), ((0.,),), (("1",),), ((10**999,),)):
        assert isolated.execute(SOURCE, rows)["status"] == "invalid_input"
    for rows in (((1.,)*65,), ((1.,),)*12_001):
        assert isolated.execute(SOURCE, rows)["status"] == "resource_limit"
    assert isolated.execute("a"*2049, ROWS)["status"] == "resource_limit"
    assert isolated.execute("a\0b", ROWS)["status"] == "invalid_source"


@pytest.mark.parametrize("reply", [b"", b"ok\n", b"ok\n"+struct.pack("!dd", math.inf, 1),
                                   b"untrusted error detail", b"ok\n"+struct.pack("!d", 1)])
def test_host_validates_binary_reply(monkeypatch, reply):
    monkeypatch.setattr(isolated, "_exchange", lambda payload: (None, reply))
    result = isolated.execute(SOURCE, ROWS)
    assert result["status"] == "worker_error" and "values" not in result
    assert "untrusted" not in str(result)


@pytest.mark.parametrize("program,error", [
    ("import time; time.sleep(10)", "timeout"),
    ("import sys; sys.stdout.buffer.write(b'0' * 200000)", "output_limit"),
])
def test_hard_stop_and_cleanup(sandbox, monkeypatch, program, error):
    processes = []
    launch = subprocess.Popen

    def record(*args, **kwargs):
        proc = launch(*args, **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(isolated, "_command", lambda: [*sandbox, "-c", program])
    monkeypatch.setattr(subprocess, "Popen", record)
    if error == "timeout":
        monkeypatch.setattr(isolated, "_TIMEOUT", .2)
    result = isolated.execute(SOURCE, ROWS)
    assert result["status"] == error and "values" not in result
    assert result["output_bytes"] <= isolated.MAX_REPLY + 1
    process, = processes
    assert process.returncode is not None and process.stdout.closed
    with pytest.raises(ChildProcessError):
        os.waitpid(process.pid, os.WNOHANG)
