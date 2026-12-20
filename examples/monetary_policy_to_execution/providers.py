"""A record archive and a column-oriented release tape. Both carry public facts only."""

import csv
from dataclasses import asdict
import json
from pathlib import Path

from qfe_infra.integration import Observation, Quantity


def write_records(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            data = asdict(row)
            print(json.dumps(data, default=str, allow_nan=False), file=stream)


def records(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            data = json.loads(line)
            spec = Quantity(**data.pop("spec"))
            yield Observation(**data, spec=spec)


def tape(path, schema):
    """An external vendor supplies a series dictionary separately from its observations."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield Observation(
                row["ticker"],
                row["series"],
                schema[row["series"]],
                None if row["number"] == "" else float(row["number"]),
                row["period"],
                row["release"],
                row["receipt"],
                row["accession"],
                row["role"],
                row["method"],
            )
