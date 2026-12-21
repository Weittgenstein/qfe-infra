"""Rebuild the seven dated US references from pinned local archives."""
import argparse
import json
from pathlib import Path

from qfe_infra.economics import editions


def rebuild(root, *, as_of, received_at):
    records = editions.household_editions(root, as_of=as_of)
    for name in ("us_rbc", "us_nk"):
        records[name] = editions.macro_edition(root, as_of=as_of, name=name)
    records["us_pricing"] = editions.pricing_edition(root, as_of=as_of, received_at=received_at)
    return records


def archive(records, directory, *, as_of):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    pins = {}
    for name, record in records.items():
        path = directory/(name+".json")
        pins[name] = record.save(path)
        restored = editions.load(path, as_of=as_of, name=name, country="US", digest=pins[name])
        if name == "us_rbc":
            editions.restore_rbc(restored, as_of=as_of, digest=pins[name])
    return pins


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("market_data"))
    parser.add_argument("--issued", required=True)
    parser.add_argument("--french-received", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = rebuild(args.root, as_of=args.issued, received_at=args.french_received)
    print(json.dumps(archive(records, args.output, as_of=args.issued), sort_keys=True, indent=2))
