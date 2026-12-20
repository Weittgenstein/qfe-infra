"""MCP identities for current clients and existing 0.2.0 launchers."""
from importlib.machinery import ModuleSpec
from typing import NamedTuple


class Names(NamedTuple):
    package: str
    skill: str
    lab: str
    missions: str
    research: str


CURRENT = Names("qfe_infra", "qfe-lab", "qfe_lab", "qfe_missions", "qfe_research")
LEGACY = Names("quant_engine", "quant-lab", "quant_lab", "quant_missions", "integrated_research")


def for_entry_point(spec: ModuleSpec) -> Names:
    """Preserve server names for existing `python -m quant_engine.*` commands."""
    return LEGACY if spec.name.partition(".")[0] == LEGACY.package else CURRENT
