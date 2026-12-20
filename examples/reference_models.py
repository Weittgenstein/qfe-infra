"""Build and reload local structural models. All survey and GDP inputs are offline."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from qfe_infra.economics import reference


def _gdp(fred):
    from qfe_infra.economics import empirical_validation as ce14, reference_gdp
    from qfe_infra.economics.study import archived_gdp

    rows, source = archived_gdp([fred], growth_only=True) if fred else ce14.synthetic_archive()
    solution = reference.solve("rbc")
    # Freeze immediately after the sixteenth first release in provider time.
    cutoff = sorted(r.known for r in rows if str(r.period) == "2018-04-01" and r.value is not None)[0]
    model = reference_gdp.estimate(solution, rows, as_of=cutoff)
    baseline, tables = ce14.empirical_validation_study(rows, source)

    def verify(restored):
        errors = {}
        frame = tables["forecasts"]
        for prior, column in (("flat", "rbc"), ("regularized", "regularized")):
            means = [reference_gdp.forecast(restored, rows, as_of=t, prior=prior)["mean"] for t in frame.as_of]
            errors[prior] = float(np.max(abs(frame[column]-means)))
        if max(errors.values()) >= 1e-10:
            raise ValueError("Frozen model disagrees with a fresh fit and replay")
        return dict(source=source, forecasts=len(frame), max_error=errors, evidence=baseline["primary"])

    return model, verify


def _hank(scf_root, as_of, ranks):
    if scf_root is None:
        model = reference.solve("hank")
    else:
        if __package__:
            from .public_surveys import SCF, read
        else:
            from public_surveys import SCF, read
        meta, archive = read(scf_root, SCF, as_of)
        with archive:
            model = reference.survey_hank(archive, source=meta, as_of=as_of, ranks=ranks)

    def verify(restored):
        p = restored.parameters
        shock = p["shock"]*p["persistence"]**np.arange(p["periods"])
        impact = reference.household_response(restored, shock, as_of=as_of)
        # Compare each young type with opposite nonlinear transitions solved in Julia.
        paths = restored.solution[-1]["paths"]
        high, low = [np.array(row["agents"])[:len(p["beta"]), 4] for row in paths[1:3]]
        error = float(np.max(abs((high-low)/2-impact["change"]))/p["shock"])
        if error >= p["response_tol"]:
            raise ValueError("Household response check failed")
        return dict(max_impact_error=error, impact=impact)

    return model, verify


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["catalog", *reference.catalog()])
    parser.add_argument("--fred", type=Path, help="Local CE14 GDP growth directory for rbc")
    parser.add_argument("--scf-root", type=Path, help="Local pinned SCF survey directory for hank")
    parser.add_argument("--as-of", help="Cutoff for local SCF receipt, defaults to now")
    parser.add_argument("--ranks", type=int, help="SCF income rank grid size, defaults to 16")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/reference_models"))
    args = parser.parse_args(argv)
    if args.fred and args.model != "rbc":
        parser.error("--fred requires rbc")
    if args.scf_root and args.model != "hank":
        parser.error("--scf-root requires hank")
    if (args.as_of or args.ranks is not None) and not args.scf_root:
        parser.error("--as-of and --ranks require --scf-root")
    if args.model == "catalog":
        print(json.dumps(reference.catalog(), indent=2))
        return
    if args.model == "rbc":
        model, verify = _gdp(args.fred)
    elif args.model == "hank":
        model, verify = _hank(args.scf_root, args.as_of or datetime.now(timezone.utc),
                              16 if args.ranks is None else args.ranks)
    else:
        model = reference.solve("aiyagari")

        def verify(restored):
            return dict(benchmarks=restored.diagnostics)

    root = args.output_dir / uuid4().hex
    root.mkdir(parents=True)
    file = root / "model.json"
    digest = model.save(file)
    restored = reference.load(file, as_of=model.card["available_at"], name=args.model,
                              parameters=model.parameters, digest=digest)
    summary = dict(model_sha256=digest, card=model.card, checks=verify(restored))
    path = root / "summary.json"
    path.write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf-8")
    print(path.resolve())


if __name__ == "__main__":
    main()
