"""Operate a dedicated local paper account. Writes require an explicit account binding."""
import argparse
from datetime import datetime
from itertools import islice
import json
from pathlib import Path
import sqlite3

from ..experiments.registry import ExperimentBusy
from .feed import historical_stream, read_stream, synthetic_stream
from .operations import Grant, run, start, status, stop


def _source(args):
    if args.snapshot:
        if not args.start or not args.end:
            raise ValueError("A snapshot needs both session bounds")
        stream = historical_stream(args.snapshot, start=args.start, end=args.end)
    elif args.input:
        stream = read_stream(args.input)
    elif args.synthetic:
        stream = synthetic_stream(args.seed, args.periods)
    else:
        stream = ()
    if args.limit is not None and args.limit < 1:
        raise ValueError("Positive input limit required")
    return islice(stream, args.limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/paper"))
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("start", "run", "status", "stop"):
        cmd = actions.add_parser(name)
        if name != "start":
            cmd.add_argument("mission_id")
        if name != "status":
            cmd.add_argument("--paper-account", required=True)
        if name in ("start", "run"):
            cmd.add_argument("--authorize-paper-agent", action="store_true")
            adapter = cmd.add_mutually_exclusive_group()
            adapter.add_argument("--model", type=Path, help="Host-selected local SmolLM2 GGUF")
            adapter.add_argument("--agent-rule", choices=("fixed", "minimum", "reduce", "expand"))
        if name == "start":
            cmd.add_argument("--clock", choices=("wall", "replay"), default="wall")
            cmd.add_argument("--rule", choices=("fixed", "minimum", "reduce", "expand"))
            cmd.add_argument("--steps", type=int)
            cmd.add_argument("--tokens", type=int)
            cmd.add_argument("--max-orders", type=int, default=64)
            cmd.add_argument("--max-age", type=int, default=60)
            cmd.add_argument("--seconds", type=int, default=3600)
        if name == "run":
            source = cmd.add_mutually_exclusive_group()
            source.add_argument("--input", type=Path, help="JSONL deliveries")
            source.add_argument("--snapshot", type=Path, help="Archived equity snapshot")
            source.add_argument("--synthetic", action="store_true")
            cmd.add_argument("--start")
            cmd.add_argument("--end")
            cmd.add_argument("--seed", type=int, default=21401)
            cmd.add_argument("--periods", type=int, default=22)
            cmd.add_argument("--limit", type=int)
            cmd.add_argument("--lose-reply", action="store_true", help="Kill local broker after next submission")
        if name in ("status", "run"):
            cmd.add_argument("--as-of", type=datetime.fromisoformat, help="Aware host time for replay only")
    args = parser.parse_args()
    try:
        agent = None
        if args.action in ("start", "run"):
            if args.authorize_paper_agent != bool(args.agent_rule or args.model):
                raise ValueError("Both paper agent permission and an adapter are required")
            if args.authorize_paper_agent:
                from ..paper_mission import resume_paper, start_paper
                from ..portfolio_mission import Constant, PortfolioModel
                from ..qah import Budget
                agent = PortfolioModel(args.model) if args.model else Constant(args.agent_rule)
        if args.action == "start":
            grant = Grant(account=args.paper_account, clock=args.clock, max_orders=args.max_orders,
                          max_age_seconds=args.max_age, lifetime_seconds=args.seconds)
            if agent is None:
                if args.steps is not None or args.tokens is not None:
                    raise ValueError("Model limits require an authorized paper agent")
                mid = start(args.root, grant=grant, rule=args.rule or "fixed")
            else:
                if args.rule:
                    raise ValueError("Cannot combine agent and direct rules")
                budget = Budget(steps=13 if args.steps is None else args.steps,
                                tokens=4096 if args.tokens is None else args.tokens,
                                seconds=args.seconds, calls=0, attempts=0)
                mid = start_paper(args.root, agent, grant=grant, paper_orders=True, budget=budget)
            result = status(args.root, mid)
        elif args.action == "status":
            result = status(args.root, args.mission_id, as_of=args.as_of)
        elif args.action == "stop":
            result = stop(args.root, args.mission_id, paper_account=args.paper_account, process=True)
        elif agent is not None:
            result = resume_paper(args.root, args.mission_id, agent, _source(args), paper_orders=True,
                                  paper_account=args.paper_account, as_of=args.as_of, lose_reply=args.lose_reply)
        else:
            result = run(args.root, args.mission_id, _source(args), paper_account=args.paper_account,
                         as_of=args.as_of, process=True, lose_reply=args.lose_reply)
        print(json.dumps(result, allow_nan=False))
        if args.action == "stop":
            return 0 if result["stopped"] else 2
        if result["phase"] in ("disconnected", "blocked", "stopping"):
            return 2
        if args.action == "run" and (result["stopped"] or result["stale"]
                                      or result["last_event"] not in ("accepted", "duplicate", None)):
            return 2
        return 0
    except (ImportError, OSError, ValueError, sqlite3.Error, ExperimentBusy):
        print(json.dumps({"error": "paper_operation_unavailable"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
