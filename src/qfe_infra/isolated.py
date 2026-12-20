"""One disposable Linux namespace per numeric factor invocation."""
from contextlib import suppress
from hashlib import sha256
import math
import os
from pathlib import Path
import selectors
import signal
import struct
import subprocess
import sys
from time import monotonic

from ._isolated_worker import ERRORS, HEADER, MAX_REPLY, MAX_ROWS, MAX_SOURCE, MAX_WIDTH


_TIMEOUT = 5.0
_BWRAP = "/usr/bin/bwrap"


def _command():
    """Fixed Ubuntu x86-64 runtime. No project tree, host root, shell, procfs or writable mounts."""
    if sys.platform != "linux" or os.uname().machine != "x86_64" or not hasattr(os, "memfd_create"):
        raise OSError("Unsupported runtime")
    runtime = f"python{sys.version_info.major}.{sys.version_info.minor}"
    interpreter = f"/usr/bin/{runtime}"
    mounts = [interpreter, f"/usr/lib/{runtime}", "/lib64/ld-linux-x86-64.so.2"]
    mounts.extend("/lib/x86_64-linux-gnu/" + lib for lib in
                  ("libc.so.6", "libm.so.6", "libexpat.so.1", "libz.so.1"))
    command = [_BWRAP, "--die-with-parent", "--unshare-all", "--unshare-user",
               "--disable-userns", "--assert-userns-disabled", "--clearenv", "--cap-drop", "ALL"]
    for item in mounts:
        command.extend(["--ro-bind", item, item])
    worker = Path(__file__).with_name("_isolated_worker.py").resolve(strict=True)
    return [*command, "--ro-bind", str(worker), "/worker.py", "--chdir", "/", "--remount-ro", "/",
            "--", interpreter, "-I", "-S", "-B", "-X", "utf8", "/worker.py"]


def _exchange(payload):
    """Anonymous stdin, capped stdout. Always kill and reap before returning on early exit."""
    command = _command()
    import fcntl

    deadline = monotonic() + _TIMEOUT
    reply = bytearray()
    with os.fdopen(os.memfd_create("windows", os.MFD_ALLOW_SEALING | os.MFD_CLOEXEC), "w+b") as data:
        data.write(payload)
        data.seek(0)
        fcntl.fcntl(data, fcntl.F_ADD_SEALS, fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK |
                    fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL)
        with selectors.DefaultSelector() as poll, subprocess.Popen(
                command, stdin=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                start_new_session=True, close_fds=True, cwd="/", env={}) as process:
            try:
                poll.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - monotonic()
                    if remaining <= 0 or not poll.select(remaining):
                        return "timeout", reply
                    part = os.read(process.stdout.fileno(), MAX_REPLY + 1 - len(reply))
                    if not part:
                        break
                    reply.extend(part)
                    if len(reply) > MAX_REPLY:
                        return "output_limit", reply
                rc = process.wait(timeout=max(0, deadline-monotonic()))
                if rc in (-signal.SIGKILL, 128 + signal.SIGKILL):
                    return "resource_limit", reply
                return ("isolation_unavailable" if rc else None), reply
            except subprocess.TimeoutExpired:
                return "timeout", reply
            finally:
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def _result(reply, count):
    if reply.startswith(b"ok\n") and len(reply) == 3 + 8*count:
        values = struct.unpack_from(f"!{count}d", reply, 3)
        if all(map(math.isfinite, values)):
            return dict(status="ok", isolated=True, values=list(values))
    for error in ERRORS:
        if reply == error.encode("ascii"):
            return dict(status=error, isolated=True)
    return dict(status="worker_error", isolated=False)


def execute(source: str, rows: tuple[tuple[float, ...], ...]) -> dict:
    """Compute one finite scalar per positive close window, or return a redacted failure."""
    start = monotonic()
    receipt = dict(isolated=False, input_bytes=0, output_bytes=0, source_sha256=None)

    def finish(status, **extra):
        return dict({**receipt, **extra}, status=status, elapsed_ms=round(1000*(monotonic()-start)))

    if type(source) is not str or not source:
        return finish("invalid_source")
    if len(source) > MAX_SOURCE:
        return finish("resource_limit")
    if not source.isascii() or "\0" in source:
        return finish("invalid_source")
    raw = source.encode("ascii")
    receipt["source_sha256"] = sha256(raw).hexdigest()
    if type(rows) is not tuple or not rows or type(rows[0]) is not tuple or not rows[0]:
        return finish("invalid_input")
    count, width = len(rows), len(rows[0])
    if count > MAX_ROWS or width > MAX_WIDTH:
        return finish("resource_limit")
    payload = bytearray(HEADER.pack(len(raw), count, width)) + raw
    layout = struct.Struct(f"!{width}d")
    try:
        for row in rows:
            if type(row) is not tuple or len(row) != width or not all(
                    (type(x) is float or type(x) is int) and x > 0 and math.isfinite(x) for x in row):
                return finish("invalid_input")
            payload.extend(layout.pack(*row))
    except (OverflowError, struct.error):
        return finish("invalid_input")
    receipt["input_bytes"] = len(payload)
    try:
        status, reply = _exchange(payload)
    except OSError:
        return finish("isolation_unavailable")
    receipt["output_bytes"] = len(reply)
    return finish(status) if status else finish(**_result(reply, count))
