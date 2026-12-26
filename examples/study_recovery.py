"""Run or resume an offline free cash flow study in a host-owned directory."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from qfe_infra.corporate.valuation import dcf, fcff
from qfe_infra.evidence_memory import Record
from qfe_infra.experiments.archive import canonical, digest
from qfe_infra.study_recovery import Plan, create, resume

INPUTS = [(100, 30, 10, 5), (105, 25, 10, 0)]
RATE = .08
GRANT = ("research",)


def calculate(mission, step):
    """Price two annual USD cash flows. No terminal value or outside effects."""
    flows = [fcff(*row) for row in INPUTS]
    if step == "valuation":
        value = dcf(flows, RATE)
        report = dict(pv=value, rate=RATE, currency="USD")
    else:
        # Independently expand investment and discounting from raw amounts.
        value = sum((y - k + d - w)/(1 + RATE)**i for i, (y, k, d, w) in enumerate(INPUTS, 1))
        error = abs(value - dcf(flows, RATE))
        if error > 1e-10:
            raise ArithmeticError("Cash flow present value mismatch")
        report = dict(reference=value, error=error, currency="USD")
    # These are the clocks of the new synthetic calculation, not filing dates.
    stamp = datetime.now(timezone.utc)
    row = Record(mission_id=mission, source_id=step, topic="cash_flows", kind="research",
                 finding="inconclusive", observed_at=stamp, published_at=stamp,
                 available_at=stamp, received_at=stamp)
    return row, canonical(report).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resume", help="Existing mission id in this root")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    code = sha256(Path(__file__).read_bytes()).hexdigest()
    plan = Plan(steps=("valuation", "control"), specification_sha256=digest([code, INPUTS, RATE]),
                attempts=3, seconds=3600, repeatable=True)
    mission = args.resume or create(args.root, plan, permissions=GRANT)
    report = resume(args.root, mission, plan, calculate, permissions=GRANT, max_steps=args.steps)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
