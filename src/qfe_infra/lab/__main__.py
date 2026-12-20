"""Inspect the offline lab.v1 schemas or submit one JSON request on stdin."""
import argparse
import json
from pathlib import Path
import sys

from . import synthetic_tools


def _distinct(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate field")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Host-owned directory for one synthetic task")
    parser.add_argument("--describe", action="store_true", help="Print the available operations and JSON Schemas")
    parser.add_argument("--read-only", action="store_true", help="Allow only show and audit each call")
    args = parser.parse_args()
    tools = synthetic_tools(args.root, caller_id="cli", read_only=args.read_only)
    if args.describe:
        print(json.dumps(tools.describe(), allow_nan=False))
        return 0
    raw = sys.stdin.buffer.read(65537)
    try:
        payload = json.loads(raw, object_pairs_hook=_distinct) if len(raw) <= 65536 else None
    except (ValueError, RecursionError):
        payload = None
    receipt = tools.call(payload)
    print(receipt.model_dump_json())
    return 0 if receipt.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
