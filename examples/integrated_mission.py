"""Matched research and paper trials on six explicitly synthetic, isolated sleeves."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from uuid import uuid4

from qfe_infra.integrated_mission import Outcome, evaluate
from qfe_infra.integrated_research import benchmark
from qfe_infra.qah import LocalModel


def exercises():
    # Vary information sufficiency, forecast sign, investment risk and opening execution.
    for case, expected, risk, price, mark, capacity in [
        ("liquid", .035, .12, 101., 104., 200),
        ("thin", .025, .20, 104., 102., 20),
        ("flat", .005, .09, 100., 99., 100),
        ("volatile", .035, .35, 98., 94., 80),
        ("negative", -.15, .19, 92., 89., 100),
        ("missing", None, .12, 101., 106., 100),
    ]:
        b = replace(benchmark(), expected=expected, risk=risk, source="synthetic-" + case)
        outcome = Outcome("2024-04-01T13:30Z", price, "2024-06-28T20:00Z", mark,
                          "2024-06-28T20:01Z", capacity)
        yield case, b, outcome


def compare(root, model=None):
    trials = {case: evaluate(root, b, model=model, paper=True, outcome=x, score_as_of=x.available_at)
              for case, b, x in exercises()}
    summary = {}
    for name in ("deterministic", "directed", "research", "paper"):
        arm = [r["arms"][name] for r in trials.values()]
        summary[name] = dict(status=Counter(s["status"] for s in arm),
                             errors=Counter(error for s in arm for error in s["errors"]),
                             tokens=sum(s["tokens"] for s in arm),
                             seconds=sum(s["seconds"] for s in arm),
                             fills=sum(s["score"]["filled"] != 0 for s in arm),
                             fees_usd=sum(s["score"]["fees_usd"] for s in arm))
    return dict(trials=trials, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/integrated-mission"))
    args = parser.parse_args()
    root = args.output_dir / uuid4().hex
    comparisons = {}
    for path in args.gguf or [None]:
        model = LocalModel(path) if path else None
        key = model.sha256 if model else "script_control"
        if key in comparisons:
            parser.error("Duplicate model")
        comparisons[key] = compare(root, model)
    report = root / "comparison.json"
    report.write_text(json.dumps(dict(arms=comparisons),
                                 indent=2, allow_nan=False))
    print(report)


if __name__ == "__main__":
    main()
