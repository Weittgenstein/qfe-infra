"""An optional second verdict on an independently reconstructed, sealed research record."""
from dataclasses import dataclass
from typing import Literal

from .experiments.archive import digest
from .lab.contract import Strict
from .research_mission import VERDICTS, audit


@dataclass(frozen=True)
class ReviewPair:
    """None selects self-review. Adapters are trusted host components, never tool arguments."""
    researcher: object
    reviewer: object | None = None

    def __post_init__(self):
        if self.reviewer is self.researcher:
            raise ValueError("Independent review requires a separate adapter")
        for adapter in (self.researcher, self.second):
            if not callable(getattr(adapter, "decide", None)):
                raise ValueError("Expected a decision adapter")

    @property
    def second(self):
        return self.researcher if self.reviewer is None else self.reviewer

    @property
    def mode(self):
        return "single" if self.reviewer is None else "isolated"


class ReviewView(Strict):
    """No chain of thought, tool handle, researcher memory, host verdict or path."""
    actions: tuple[str, ...] = VERDICTS
    primary: str
    direction: Literal["positive", "negative"]
    effect: float | None
    adjusted: float
    days: int
    failed: int
    archived_through: str
    prior_proposal: str | None
    tokens_left: int
    steps_left: int = 1
    permissions: tuple[()] = ()


def handoff(summary):
    analysis = summary["analysis"]
    return dict(mission=summary["mission_id"], experiment=summary["experiment_id"],
                inputs=summary["input_sha256"], package=summary["package_sha256"],
                plan=analysis["plan_sha256"], through=analysis["archived_through"],
                family=digest(analysis["family"]), evidence=digest(summary["evidence"]),
                proposal=digest(summary["proposed_conclusion"]))


def review_view(summary, tools, tokens_left):
    """Re-read validation and replay evidence from the registry instead of trusting the author."""
    verified = audit(tools, summary)
    if (verified != summary["analysis"] or summary["handoff"] != handoff(summary)
            or digest(summary["handoff"]) != summary["handoff_sha256"]):
        raise ValueError("Handoff mismatch")
    primary = verified["primary"]
    previous = summary["proposed_conclusion"] if summary["mode"] == "single" else None
    return ReviewView(primary=primary["candidate"], direction=summary["task"]["direction"],
                      effect=primary["mean"], adjusted=primary["p_holm"], days=primary["days"],
                      failed=sum(row["reason"] is not None for row in verified["family"]),
                      archived_through=verified["archived_through"], prior_proposal=previous,
                      tokens_left=tokens_left)
