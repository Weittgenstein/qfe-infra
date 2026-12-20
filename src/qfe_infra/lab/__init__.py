"""Permission-scoped tools for offline experiments. Install the tools extra."""
from .contract import Caller, Mission, Receipt, VERSION
from .service import LabTools

__all__ = ["Caller", "Mission", "Receipt", "VERSION", "LabTools", "synthetic_tools"]


def synthetic_tools(root, *, caller_id, read_only=False):
    """Bind the same offline mission to CLI and stdio hosts."""
    grants = frozenset({"show", "declare", "run", "replay"})
    caller = Caller(caller_id=caller_id, permissions=frozenset({"show"}) if read_only else grants)
    return LabTools(root, mission=Mission(mission_id="synthetic", permissions=grants), caller=caller)
