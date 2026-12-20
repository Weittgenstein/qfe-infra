"""Declare, execute and independently replay a local family of factor trials."""
import argparse
import json
from pathlib import Path
import sqlite3

from . import Registry, declare_family


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/experiments"))
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("declare", help="Freeze an ordered Cartesian product of trial settings")
    plan.add_argument("--hypothesis", required=True)
    source = plan.add_mutually_exclusive_group()
    source.add_argument("--snapshot", type=Path)
    source.add_argument("--seed", type=int, help="Synthetic data seed (default 42)")
    plan.add_argument("--factors", nargs="+")
    plan.add_argument("--expression", action="append", metavar="NAME=FORMULA", default=[],
                      help="Add a typed expression to the trial family (repeatable)")
    plan.add_argument("--budget", type=int, help="Number of generated factor formulas")
    plan.add_argument("--search-seed", type=int, default=13)
    plan.add_argument("--horizons", type=int, nargs="+", default=[5])
    plan.add_argument("--scales", choices=["none", "zscore", "rank"], nargs="+", default=["zscore"])
    plan.add_argument("--clip", choices=["none", "mad"], default="mad")
    plan.add_argument("--train-end")
    plan.add_argument("--validation-end")
    plan.add_argument("--embargo", type=int, default=0)
    plan.add_argument("--groups", type=int, default=3)
    plan.add_argument("--minimum", type=int, default=3)
    plan.add_argument("--min-days", type=int, default=5)
    plan.add_argument("--round-trip-bps", type=float, default=0.)
    commands.add_parser("list", help="List registered families")
    for command, help_text in [
        ("run", "Resume the original family"), ("replay", "Compare fresh attempts with the originals"),
        ("show", "Show the declaration and attempt history"), ("export", "Publish JSON and CSV")]:
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("id")
        if command == "run":
            sub.add_argument("--limit", type=int, help="Maximum new attempts in this invocation")
            sub.add_argument("--retry-failed", action="store_true")
    return parser


def main():
    parser = _parser()
    args = parser.parse_args()
    try:
        registry = Registry(args.root)
        if args.command == "declare":
            options = {k: v for k, v in vars(args).items() if k not in ("command", "root")}
            print(declare_family(registry, **options))
        elif args.command == "list":
            print(json.dumps(registry.catalog(), ensure_ascii=False))
        elif args.command == "show":
            print(json.dumps(dict(declaration=registry.describe(args.id), runs=registry.history(args.id)),
                             ensure_ascii=False, indent=2))
        elif args.command == "export":
            print(registry.export(args.id) / "summary.json")
        else:
            if args.command == "run":
                attempts = registry.run(args.id, limit=args.limit, retry_failed=args.retry_failed)
                ok = not registry.comparison(args.id).status.eq("failed").any()
            else:
                attempts = registry.replay(args.id)
                ok = all(r["matched"] for r in attempts)
            print(json.dumps(dict(experiment_id=args.id, ok=ok, attempts=attempts), allow_nan=False))
            return 0 if ok else 1
    except (ValueError, RuntimeError, KeyError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
