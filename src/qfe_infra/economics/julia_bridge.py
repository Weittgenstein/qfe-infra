"""CE1: isolated Julia batch over the exact dated sample selected in Python."""
from hashlib import sha256
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from ..fundamentals.statements import _instant


PROJECT = Path(__file__).with_name("julia")
DEPOT = Path("outputs/ce-depot")
TOL = 1e-10


def _encode(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _manifest(sample, cutoff):
    periods = sample.index.levels[0]
    pairs = sample.index.droplevel("period").unique()
    if len(sample) != len(periods) * len(pairs) or not sample.index.is_unique:
        raise ValueError("CE1 requires a balanced panel")
    keys = {pair: i for i, pair in enumerate(pairs, 1)}
    rows, vintages = [], []
    for r in sample.itertuples():
        day, asset, investor = r.Index
        known = max(r.published_at, r.available_at).value
        if known > cutoff.value:
            raise ValueError("Future observation")
        rows.append([int(periods.get_loc(day))+1, keys[asset, investor], known,
                     r.quantity, r.price, r.supply_shift])
        vintages.append([r.source, r.revision, r.published_at.value, r.available_at.value])
    data = dict(schema="ce.demand.v1", cutoff_ns=cutoff.value,
                units=["shares", "USD/share", "standardized shock"],
                periods=[d.isoformat() for d in periods], pairs=list(pairs), rows=rows)
    # Keep provider metadata on the Python side. The request ID must not affect snapshot identity.
    snapshot = sha256(_encode(dict(data, vintages=vintages))).hexdigest()
    return dict(data, request_id=uuid4().hex, snapshot_sha256=snapshot)


def _invoke(raw, *, julia, depot, timeout, script="demand.jl"):
    env = dict(PATH=os.environ.get("PATH", ""), HOME=os.environ.get("HOME", ""),
               JULIA_DEPOT_PATH=str(Path(depot).resolve()) + os.pathsep,
               JULIA_LOAD_PATH=os.pathsep.join(["@", "@stdlib"]), JULIA_PKG_OFFLINE="true",
               OPENBLAS_NUM_THREADS="1")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "request.json"
        path.write_bytes(raw)
        cmd = [julia, "--startup-file=no", "--history-file=no", "--threads=1",
               f"--project={PROJECT}", PROJECT / script, path]
        try:
            result = subprocess.run(cmd, env=env, cwd=tmp, capture_output=True, timeout=timeout, check=True)
        except FileNotFoundError:
            raise RuntimeError("Julia executable unavailable") from None
        except subprocess.TimeoutExpired:
            raise RuntimeError("Julia solve timeout") from None
        except subprocess.CalledProcessError:
            raise RuntimeError("Julia solve failed. Check the Julia environment and inputs.") from None
        return result.stdout


def _verify(req, raw, output, slope):
    try:
        data = json.loads(output)
        for key in ("schema", "request_id", "snapshot_sha256", "units", "cutoff_ns"):
            if type(data[key]) is not type(req[key]) or data[key] != req[key]:
                raise ValueError(key)
        if data["input_sha256"] != sha256(raw).hexdigest() or data["status"] != "ok":
            raise ValueError("Input or solver failure")
        if not all(isinstance(data[k], str) and data[k] for k in ("julia", "json_version")):
            raise ValueError("Missing versions")
        for k in ("beta", "residual", "first_seconds", "repeat_seconds", "repeat_bytes", "peak_rss_bytes"):
            if (type(data[k]) not in (float, int) or not math.isfinite(data[k])
                    or (k not in ("beta", "residual") and data[k] < 0)):
                raise ValueError(k)
        rows = data.pop("rows")
        if len(rows) != len(req["rows"]) or any(
            len(row) != 5 or any(type(v) is not int for v in row[:2]) or
            any(type(v) not in (int, float) for v in row[2:]) for row in rows
        ):
            raise ValueError("Incomplete result")
        returned = pd.DataFrame(rows).set_index([0, 1])
        source = pd.DataFrame(req["rows"]).set_index([0, 1])
        if not returned.index.is_unique or set(source.index) != set(returned.index):
            raise ValueError("Invalid row keys")
        values = source[[3, 4, 5]].astype(float)
        values[[3, 4]] = np.log(values[[3, 4]])
        expected = (values - values.groupby(level=0).transform("mean")
                    - values.groupby(level=1).transform("mean") + values.mean())
        actual = returned.reindex(source.index).to_numpy(dtype=float)
        if not np.allclose(expected, actual, rtol=0, atol=TOL):
            raise ValueError("Invalid within transformation")
        y, x, z = actual.T
        residual = float(z @ (y - data["beta"]*x) / len(z))
        if (abs(residual) > TOL or abs(residual-data["residual"]) > TOL
                or not math.isfinite(slope) or abs(slope-data["beta"]) > TOL):
            raise ValueError("IV mismatch")
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError("Invalid Julia demand response") from exc
    return data


def verify_demand(holdings, *, as_of, identification, julia="julia", depot=DEPOT, timeout=90):
    """Compare a just-identified point estimate. No Julia installation is touched at import."""
    from .demand import estimate_demand
    study = estimate_demand(holdings, as_of=as_of, identification=identification)
    slope = float(study.iv.regression.params.log_price)
    start = perf_counter()
    req = _manifest(study.sample, _instant(as_of))
    raw = _encode(req)
    prepared = perf_counter()
    output = _invoke(raw, julia=julia, depot=depot, timeout=timeout)
    finished = perf_counter()
    data = _verify(req, raw, output, slope)
    sources = (Path(__file__), PROJECT.parent / "demand.py", PROJECT / "demand.jl")
    return dict(**data, observations=len(req["rows"]), python_beta=slope,
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
                abs_error=abs(slope-data["beta"]), tolerance=TOL, library=version("linearmodels"),
                preparation_seconds=prepared-start, subprocess_seconds=finished-prepared,
                validation_seconds=perf_counter()-finished, request_bytes=len(raw), response_bytes=len(output),
                manifest_sha256=sha256((PROJECT / "Manifest.toml").read_bytes()).hexdigest())
