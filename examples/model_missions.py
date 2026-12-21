"""Run synthetic fitting and scientific review with scripts or one offline GGUF."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from uuid import uuid4

from qfe_infra import model_mission as fit
from qfe_infra import model_mission_review as review
from qfe_infra.experiments.archive import digest
from qfe_infra.qah import LocalModel


def run(output_dir, model=None):
    path = output_dir / uuid4().hex
    path.mkdir(parents=True, mode=0o700)
    analyst = fit.Analyst() if model is None else model
    reviewers = [review.Reviewer(), review.ApproveAll()] if model is None else [model]
    studies = {name: fit.benchmark(name) for name in ("persistence", "weak", "saving")}
    design = dict(studies={k: v.record() for k, v in studies.items()}, cases=[asdict(c) for c in review.cases()],
                  orders=[False, True], fit_budget=fit.LIMITS.model_dump(), review_budget=review.LIMITS.model_dump(),
                  model_sha256=getattr(model, "sha256", None), analyst=type(analyst).__name__,
                  reviewers=[type(item).__name__ for item in reviewers])
    (path / "design.json").write_text(json.dumps(design, indent=2), encoding="utf8")
    result = dict(design_sha256=digest(design), fits={}, review=[])
    for name, study in studies.items():
        mid = fit.create(path, study, analyst, permissions=fit.GRANT)
        summary = fit.resume(path, mid, study, analyst)
        record = dict(summary=summary)
        if summary["status"] == "completed":
            report = fit.approved(path, mid)
            record.update(report=report, replay_errors=fit.review(study, report))
        result["fits"][name] = record
    for reviewer in reviewers:
        ids = []
        for case in review.cases():
            for reverse in design["orders"]:
                mid = review.create(path, case, reviewer, permissions=fit.GRANT, reverse=reverse)
                review.resume(path, mid, case, reviewer, reverse=reverse)
                ids.append(mid)
        result["review"].append(review.score(path, ids))
    report = path / "report.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    print(run(args.output_dir, LocalModel(args.model) if args.model else None))
