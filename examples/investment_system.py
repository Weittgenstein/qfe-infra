"""Reproduce a cash-funded protection comparison, dynamic hedge test and venue replay."""
import argparse
import json
from pathlib import Path
from uuid import uuid4

from qfe_infra.investment import Account, Put, audit, control_study, execute, execution_study, protect


def compare():
    start, end = "2025-01-02T21:00Z", "2026-01-02T21:00Z"
    contract = Put("PUT", "IX", 10000, end, 10)
    book = Account(120000, puts=[contract])
    marks = {"A": 1000, "IX": 10000, "PUT": 100}
    outcomes = [{"A": 500, "IX": 5000}, {"A": 1200, "IX": 12000}, {"A": 1500, "IX": 15000}]
    intent, rows = protect(book, {"A": 100}, marks, contract, outcomes, as_of=start,
                           horizon=end, tail=.5, gamma=1.)
    execution = execute(book, intent, decision_at=start, open_at="2025-01-03T14:30Z",
                        close_prices=marks, open_prices=marks, depth={"A": 200, "PUT": 6},
                        rule="optimal")
    book.expire(end, outcomes[0])
    ledger = audit(book)
    nav = book.nav(outcomes[0])
    return dict(protection=rows, execution=execution, events=book.events, ledger=ledger,
                first_scenario_nav=nav, control=control_study(), capacity=execution_study())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/investment"))
    args = parser.parse_args()
    result = compare()
    path = args.output_dir / uuid4().hex / "synthetic.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
