"""Content-addressed local inputs, outputs and implementation identity."""
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import pandas as pd


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


def checksum(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def revision():
    package = Path(__file__).resolve().parents[1]
    files = {str(p.relative_to(package)): checksum(p) for p in sorted(package.rglob("*.py"))}
    versions = {name: version(name) for name in ("numpy", "pandas", "pyarrow")}
    versions["python"] = platform.python_version()

    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=package,
                                       stderr=subprocess.DEVNULL, text=True).strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--", "."))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return dict(commit=commit, dirty=dirty, package_sha256=digest(files), versions=versions)


def store_table(root, frame):
    """Publish a complete Parquet file once, including its index and column axes."""
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as directory:
        path = Path(directory) / "table.parquet"
        frame.to_parquet(path, engine="pyarrow", index=True)
        key = checksum(path)
        try:
            (root / f"{key}.parquet").hardlink_to(path)
        except FileExistsError:
            verify_table(root, key)
    return key


def verify_table(root, key):
    path = root / f"{key}.parquet"
    if not path.is_file() or checksum(path) != key:
        raise ValueError("Missing or corrupt experiment table")
    return path
