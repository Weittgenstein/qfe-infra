"""A single-flight, private stdio connection to the local paper broker (POSIX)."""
import json
from math import isfinite
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ, EVENT_WRITE
import signal
import subprocess
import sys
from threading import Lock
from time import monotonic

# Isolated Python does not add the script directory or use PYTHONPATH. Pin the
# child to the same package installation as this file, including wheel tests.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from qfe_infra.paper.contract import (AccountId, Conflict, Disconnected, Frame, Message,
                                         Order, Positive, Snapshot)

_VERSION = "paper.stdio.v1"
_MAX = 4*1024*1024


class _Bind(Message):
    account: AccountId
    create: bool
    initial_cash: Positive


def _distinct(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate field")
    return obj


def _invalid(_):
    raise ValueError("Invalid number")


def _encode(seq, tag, body):
    raw = json.dumps([_VERSION, seq, tag, body], separators=(",", ":"), allow_nan=False).encode()+b"\n"
    if len(raw) > _MAX:
        raise ValueError("Oversize paper packet")
    return raw


def _decode(raw, expected):
    if len(raw) > _MAX or not raw.endswith(b"\n") or raw.count(b"\n") != 1:
        raise ValueError("Invalid paper framing")
    data = json.loads(raw.decode("utf8"), object_pairs_hook=_distinct, parse_constant=_invalid)
    if (type(data) is not list or len(data) != 4 or data[0] != _VERSION or type(data[1]) is not int
            or data[1] != expected or type(data[2]) is not str):
        raise ValueError("Invalid paper packet")
    return data[2], data[3]


def _dispatch(broker, op, body):
    # Explicit method allowlist. Neither the database path nor any executable
    # or connection settings can be changed over the channel.
    if op == "snapshot" and body is None:
        return broker.snapshot().model_dump(mode="json")
    if op == "lookup" and type(body) is str:
        order = broker.lookup(body)
        return order.model_dump(mode="json") if order else None
    if op == "advance":
        broker.advance(Frame.model_validate_json(json.dumps(body)))
    elif op in ("submit", "submit_drop"):
        broker.submit(Order.model_validate(body))
    elif op == "halt" and body is None:
        broker.halt()
    else:
        raise ValueError("Unexpected paper operation")


def _serve(path):
    from qfe_infra.paper.broker import PaperBroker

    seq = 0
    while raw := sys.stdin.buffer.readline(_MAX+1):
        seq += 1
        try:
            op, body = _decode(raw, seq)
        except (ValueError, RecursionError):
            return
        try:
            if seq == 1:
                if op != "bind":
                    return
                settings = _Bind.model_validate(body)
                broker = PaperBroker(path, **settings.model_dump())
                result = broker.account
            else:
                result = _dispatch(broker, op, body)
                if op == "submit_drop" and __name__ == "__main__":
                    # Lose the acknowledgment after the durable submission.
                    os.kill(os.getpid(), signal.SIGKILL)
            tag = "ok"
        except Conflict:
            tag, result = "conflict", None
        except ValueError:
            tag, result = "invalid", None
        except Disconnected:
            return
        sys.stdout.buffer.write(_encode(seq, tag, result))
        sys.stdout.buffer.flush()
        if seq == 1 and tag != "ok":
            return


def _exchange(process, packet, timeout):
    """One deadline for both pipes, including a stalled writer or partial response."""
    deadline = monotonic()+timeout
    payload = memoryview(packet)
    reply = bytearray()
    with DefaultSelector() as selector:
        selector.register(process.stdin, EVENT_WRITE)
        while True:
            left = deadline-monotonic()
            if left <= 0 or not selector.select(left):
                raise TimeoutError
            if payload:
                sent = os.write(process.stdin.fileno(), payload)
                payload = payload[sent:]
                if not payload:
                    selector.unregister(process.stdin)
                    selector.register(process.stdout, EVENT_READ)
            else:
                block = os.read(process.stdout.fileno(), 65536)
                if not block or len(reply)+len(block) > _MAX:
                    raise Disconnected("Incomplete paper reply")
                reply.extend(block)
                if b"\n" in block:
                    return reply


class ProcessBroker:
    """One local account per process. A failed exchange requires explicit reconnection."""

    def __init__(self, path, account, *, create=False, initial_cash=10_000_000, timeout=5.):
        settings = _Bind(account=account, create=create, initial_cash=initial_cash)
        if type(timeout) not in (int, float) or not 0 < timeout <= 60 or not isfinite(timeout):
            raise ValueError("Expected a timeout in (0,60] seconds")
        path = os.fspath(path)
        if not isinstance(path, str) or not path or path.startswith(("file:", ":")) or "://" in path:
            raise ValueError("Expected a local paper database path")
        self._timeout = timeout
        self._account = account
        self._seq = 0
        self._drop = False
        self._lock = Lock()
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), path],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                env={"LC_ALL": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        except OSError as exc:
            raise Disconnected("Cannot start local paper broker") from exc
        try:
            os.set_blocking(self._process.stdin.fileno(), False)
            os.set_blocking(self._process.stdout.fileno(), False)
            self._call("bind", settings.model_dump())
        except BaseException:
            self.close()
            raise

    @property
    def account(self):
        return self._account

    def _call(self, op, body=None):
        if not self._lock.acquire(blocking=False):
            raise Disconnected("Paper connection busy")
        try:
            if self._process.poll() is not None or self._process.stdin.closed:
                raise Disconnected("Paper connection closed")
            packet = _encode(self._seq+1, op, body)
            self._seq += 1
            try:
                reply = _exchange(self._process, packet, self._timeout)
                tag, result = _decode(reply, self._seq)
                if tag == "ok":
                    if op == "snapshot":
                        snap = Snapshot.model_validate_json(json.dumps(result))
                        if snap.account == self.account:
                            return snap
                    elif op == "lookup" and result is not None:
                        order = Order.model_validate(result)
                        if order.client_id == body:
                            return order
                    elif (op == "bind" and result == self.account) or (op != "bind" and result is None):
                        return
                    raise ValueError("Unexpected reply")
                if tag not in ("invalid", "conflict") or result is not None:
                    raise ValueError("Invalid status")
            except (ValueError, OSError, RecursionError):
                self.close()
                raise Disconnected("Paper reply lost. Reconcile before continuing.") from None
            if tag == "conflict":
                raise Conflict("Paper state conflict")
            raise ValueError("Invalid paper request")
        finally:
            self._lock.release()

    def lose_next_reply(self):
        """Fault drill for the next submission. Other operations do not consume it."""
        self._drop = True

    def advance(self, frame: Frame) -> None:
        self._call("advance", Frame.model_validate(frame).model_dump(mode="json"))

    def submit(self, order: Order) -> None:
        self._call("submit_drop" if self._drop else "submit", Order.model_validate(order).model_dump())

    def lookup(self, client_id: str) -> Order | None:
        if type(client_id) is not str:
            raise ValueError("Expected client ID")
        return self._call("lookup", client_id)

    def snapshot(self) -> Snapshot:
        return self._call("snapshot")

    def halt(self) -> None:
        self._call("halt")

    def close(self):
        """Disconnect this adapter without halting the account or changing orders."""
        process = self._process
        process.stdin.close()
        process.stdout.close()
        if process.poll() is None:
            process.kill()
        try:
            process.wait(timeout=1.)
        except subprocess.TimeoutExpired as exc:
            raise Disconnected("Local paper broker did not terminate") from exc

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__" and len(sys.argv) == 2:
    _serve(sys.argv[1])
