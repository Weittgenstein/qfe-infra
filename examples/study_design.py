"""An analyst can prefer a local design, escalate or decline the question."""
from qfe_infra.research_design import Design, review


def proposals():
    design = Design(
        estimand="Quarterly spending change by initial liquid balance after a policy surprise",
        minimum="Compare weighted group means around news with a pre-period placebo",
        identification="Descriptive unless news is exogenous conditional on dated controls",
        competing_explanation="Contemporaneous labor income news changes spending",
        falsifier="Test whether future surprises predict prior consumption",
        stop_if="No dated household spending or no way to define initial ranks",
        escalate_if="Counterfactual requires modeling locked retirement balances",
        additional_inputs=("asset mapping", "income transition"),
        additional_assumptions=("Mandatory contributions", "Perfect foresight after announcement"),
    )
    first = ("household panel", "surprise series")
    common = dict(period="quarter", required=first, available=first, authorized=True)
    yield review(design, route="local", method="survey-weighted difference", **common)
    yield review(design, route="catalog", method="distributional_hank", escalate=True,
                 evidence="A change in contribution rules has no support in this sample", **common)
    yield review(design, route="stop", method=None, period="quarter", required=first,
                 available=(), stop_reason="Only national aggregates are observable")


if __name__ == "__main__":
    for result in proposals():
        print(result["status"], result.get("missing", result.get("reason")))
