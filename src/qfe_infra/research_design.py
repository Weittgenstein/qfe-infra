"""Review an analyst's proposed study before spending a calculation budget."""
from dataclasses import dataclass

from .capabilities import constraints, discover


@dataclass(frozen=True)
class Design:
    """One estimand, with the first analysis and a conditional next step."""

    estimand: str
    minimum: str
    identification: str
    competing_explanation: str
    falsifier: str
    stop_if: str
    escalate_if: str = ""
    additional_inputs: tuple[str, ...] = ()
    additional_assumptions: tuple[str, ...] = ()


def _specified(text):
    return isinstance(text, str) and bool(text.strip())


def review(design: Design, *, route, method, period, required, available,
           authorized=False, escalate=False, evidence="", stop_reason=""):
    """Check declared prerequisites and return the unresolved scientific questions.

    A host supplies the actual available inputs and grant status. A route can
    be 'catalog', 'external', 'local' or 'stop'. A proposal never grants access.
    """
    if type(authorized) is not bool or type(escalate) is not bool:
        raise ValueError("Expected explicit grant and escalation flags")
    if not isinstance(design, Design) or not all(_specified(t) for t in (
        design.estimand, design.minimum, design.identification, design.competing_explanation,
        design.falsifier, design.stop_if, period
    )):
        raise ValueError("Specify the minimal design, identification, challenge and stopping rule")
    for fields in (required, available, design.additional_inputs, design.additional_assumptions):
        if not isinstance(fields, (list, tuple)) or not all(map(_specified, fields)):
            raise ValueError("Expected named inputs and assumptions")
    if route == "stop":
        if not _specified(stop_reason) or escalate:
            raise ValueError("Explain why the study must stop")
        return dict(status="abstain", reason=stop_reason, estimand=design.estimand)
    if route not in ("catalog", "external", "local") or not _specified(method) or not required:
        raise ValueError("Name the computational route and required inputs")
    if stop_reason:
        raise ValueError("A stopping reason requires abstention")

    issues = []
    needs = set(required)
    if escalate:
        if (not _specified(design.escalate_if) or not _specified(evidence)
                or not design.additional_assumptions):
            issues.append("unjustified_escalation")
        needs.update(design.additional_inputs)
    missing = sorted(needs.difference(available))
    if missing:
        issues.append("missing_inputs")
    if not authorized:
        issues.append("missing_grant")
    card = None
    if route == "catalog":
        card = discover("inspect", method)
        for reason in constraints(method, period=period, inputs_ready=not missing, authorized=authorized):
            if reason not in issues:
                issues.append(reason)

    return dict(status="blocked" if issues else "reviewable", issues=issues, missing=missing,
                route=route, method=method, period=period, estimand=design.estimand,
                minimum=design.minimum, identification=design.identification,
                challenge=design.competing_explanation, falsifier=design.falsifier,
                stop_if=design.stop_if, method_facts=card,
                escalation=(dict(trigger=design.escalate_if, evidence=evidence,
                                 assumptions=list(design.additional_assumptions)) if escalate else None))
