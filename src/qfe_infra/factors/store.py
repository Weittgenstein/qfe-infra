"""Immutable, content-addressed Parquet snapshots of raw factor tables."""

from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..universe.membership import session_label
from . import builtin


def _key(spec):
    return sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _spec(engine, names, as_of, eligible_only, revision):
    factors = [engine.registry.get(name) for name in names]
    if any(getattr(f.formula, "__module__", None) != builtin.__name__ for f in factors):
        if not isinstance(revision, str) or not revision.strip():
            raise ValueError("Provide an explicit revision for custom factor code and dependencies")
    panel = engine.panel
    cutoff = panel.sessions[-1] if as_of is None else session_label(as_of)
    fields = {"observed", "eligible"}
    for factor in factors:
        fields.update(factor.inputs)
    hashes = {}
    for name in sorted(fields):
        frame = panel.history(name, as_of=cutoff)
        hashes[name] = sha256(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()).hexdigest()
    return dict(format_version=1, factors=[f.metadata() for f in factors],
                revision=revision, symbols=list(panel.symbols), as_of=cutoff.isoformat(),
                eligible_only=eligible_only, fields=hashes, pandas=pd.__version__, numpy=np.__version__,
                code={name: _checksum(Path(__file__).with_name(name))
                      for name in ("operators.py", "builtin.py", "engine.py")})


class FactorStore:
    def __init__(self, root="market_data/factors"):
        self.root = Path(root)

    def _manifest(self, key):
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid cache key")
        data = json.loads((self.root / key / "manifest.json").read_text(encoding="utf-8"))
        if _key(data["spec"]) != key:
            raise ValueError("Factor manifest does not match cache key")
        return data

    def catalog(self):
        """List persisted runs and their definitions without loading the matrices."""
        return [{**self._manifest(p.parent.name), "key": p.parent.name}
                for p in sorted(self.root.glob("*/manifest.json"))
                if not p.parent.name.startswith(".")]

    def load(self, key):
        manifest = self._manifest(key)
        path = self.root / key / "values.parquet"
        if _checksum(path) != manifest["sha256"]:
            raise ValueError("Factor table checksum mismatch")
        frame = pd.read_parquet(path, engine="pyarrow")
        frame.attrs["factors"] = manifest["spec"]["factors"]
        frame.attrs["cache_key"] = key
        return frame

    def compute(self, engine, names, *, as_of=None, eligible_only=True, revision=None):
        if isinstance(names, str):
            raise ValueError("Pass a sequence of factor names")
        names = tuple(names)
        spec = _spec(engine, names, as_of, eligible_only, revision)
        key = _key(spec)
        target = self.root / key
        if target.exists():
            return self.load(key)
        result = engine.compute(names, as_of=as_of, eligible_only=eligible_only)
        self.root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.root, prefix=".incomplete-") as tmp:
            stage = Path(tmp) / "snapshot"
            stage.mkdir()
            path = stage / "values.parquet"
            result.to_parquet(path, engine="pyarrow", index=True)
            manifest = dict(spec=spec, rows=len(result), sha256=_checksum(path),
                            created_at=datetime.now(timezone.utc).isoformat())
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            try:
                stage.rename(target)
            except OSError:
                if not target.exists():
                    raise
                return self.load(key)
        result.attrs["cache_key"] = key
        return result
