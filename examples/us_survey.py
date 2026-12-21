"""Build dated US household moments offline. Optionally acquire missing public SCF files."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

from qfe_infra.economics.us_survey import PINS, scf_moments


def fetch_missing(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, expected in PINS.items():
        path, receipt = root/name, root/(name+".json")
        if path.exists() != receipt.exists():
            raise ValueError("Incomplete archive pair")
        if path.exists():
            continue
        url = "https://www.federalreserve.gov/econres/files/"+name
        with urlopen(url, timeout=90) as response:
            data = response.read(40_000_001)
            stamp = response.headers["Last-Modified"]
        if not stamp or sha256(data).hexdigest() != expected:
            raise ValueError("Unrecognized SCF edition")
        with path.open("xb") as f:
            f.write(data)
        with receipt.open("x") as f:
            json.dump(dict(url=url, sha256=expected, bytes=len(data), last_modified=stamp,
                           ingested_at=datetime.now(timezone.utc).isoformat()), f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("market_data/expansion/survey"))
    parser.add_argument("--as-of")
    parser.add_argument("--fetch-missing", action="store_true")
    args = parser.parse_args()
    if args.fetch_missing:
        fetch_missing(args.root)
    result = scf_moments(args.root, as_of=args.as_of or datetime.now(timezone.utc))
    print(json.dumps(result, allow_nan=False, indent=2))
