"""Versioned, deterministic Julia benchmarks and independent Python diagnostics."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import platform
from time import perf_counter
from uuid import uuid4

import numpy as np

from .julia_bridge import DEPOT, PROJECT, _encode, _invoke


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array(values, shape):
    x = np.asarray(values)
    require(x.shape == shape and x.dtype.kind in "fiu" and np.isfinite(x).all(), "Invalid solver table")
    return x.astype(float)


def benchmark(name, units, parameters, verify, *, depot=DEPOT, julia="julia", timeout=90):
    require(name in ("households", "dsge", "continuous", "hank", "measurement", "equilibrium",
                     "exchange", "crowding", "investment", "asset_demand", "liquidity", "macro_finance",
                     "structural_inference", "product_market", "dynamic_firm", "production_pricing",
                     "industry_game"),
            "Unknown structural model")
    schema = f"ce.{name}.v1"
    script = name + ".jl"
    request = dict(schema=schema, units=units, parameters=parameters)
    start = perf_counter()
    fingerprint = sha256(_encode(request)).hexdigest()
    request["request_id"] = uuid4().hex
    raw = _encode(request)
    prepared = perf_counter()
    output = _invoke(raw, julia=julia, depot=depot, timeout=timeout, script=script)
    returned = perf_counter()
    try:
        data = json.loads(output)
        require(data["status"] == "ok" and data["input_sha256"] == sha256(raw).hexdigest()
                and all(data[k] == request[k] for k in ("schema", "units", "request_id")),
                "Mismatched Julia result")
        for k in ("julia", "json_version"):
            require(isinstance(data[k], str) and data[k], "Missing runtime version")
        for k in ("first_seconds", "repeat_seconds", "repeat_bytes", "peak_rss_bytes"):
            require(type(data[k]) in (float, int) and isfinite(data[k]) and data[k] >= 0, "Invalid timings")
        result = data.pop("result")
        diagnostics = verify(parameters, result)
        _encode(diagnostics)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("Malformed structural result") from exc
    sources = [PROJECT / f for f in ("batch.jl", script, "Project.toml", "Manifest.toml")]
    sources.extend([Path(__file__), PROJECT.parent / "julia_bridge.py", PROJECT.parent / (name+".py")])
    if name == "industry_game":
        sources.append(PROJECT.parent / "transmission.py")
    if name == "product_market":
        sources.append(PROJECT.parent.parent / "econometrics" / "causal.py")
    if name == "dynamic_firm":
        sources.append(PROJECT.parent / "investment.py")
    if name == "production_pricing":
        sources.extend([PROJECT.parent / "dynamic_firm.py", PROJECT.parent / "investment.py",
                        PROJECT.parent.parent / "corporate" / "valuation.py"])
    if name == "asset_demand":
        sources.extend(PROJECT.parent / f for f in ("investment.py", "_asset_iv.py", "demand.py"))
        sources.append(PROJECT.parent.parent / "econometrics" / "causal.py")
    if name == "liquidity":
        sources.extend(PROJECT.parent / f for f in ("information.py", "asset_demand.py"))
    if name == "macro_finance":
        sources.extend([PROJECT / "hank.jl", PROJECT.parent / "hank.py"])
    if name == "structural_inference":
        sources.extend(PROJECT.parent / f for f in ("liquidity.py", "information.py"))
    data.update(parameters=parameters, snapshot_sha256=fingerprint, python=platform.python_version(),
                numpy=np.__version__, source_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in sources},
                preparation_seconds=prepared-start, subprocess_seconds=returned-prepared,
                validation_seconds=perf_counter()-returned, request_bytes=len(raw), response_bytes=len(output),
                diagnostics=diagnostics)
    return data, result
