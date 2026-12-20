"""Host duration accounting for local missions. Independent of simulated market clocks."""
from functools import cache
from hashlib import sha256
from pathlib import Path
import time


@cache
def _boot_id():
    try:
        return sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()
    except OSError:
        return None


def _boot_clock():
    """A cross-process clock including suspended time on Linux."""
    try:
        if (boot := _boot_id()) is not None:
            return boot, time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def start_timer():
    stamp = _boot_clock()
    return None if stamp is None else dict(boot=stamp[0], tick=stamp[1], spent=0.)


def elapsed(state, now):
    """Charge offline time. Never refund a previous charge after a wall clock correction.

    Update the worker's anchor in memory. MissionStore checkpoints it atomically
    with the corresponding event. Negative durations fail the host gates.
    """
    wall = now-state["start"]
    anchor = state.get("timer")
    if anchor is None:
        return wall  # Legacy checkpoint or no suspend-aware clock at creation.
    stamp = _boot_clock()
    if stamp is None:
        return -1.  # Missing evidence must never erase a previously valid origin.
    if stamp[0] != anchor["boot"]:
        # Uptime cannot be compared across boots. Require a consistent wall time.
        if wall < anchor["spent"]:
            return -1.
        anchor.update(boot=stamp[0], tick=stamp[1], spent=wall)
        return wall
    if stamp[1] < anchor["tick"]:
        return -1.
    s = state["summary"]
    if wall < 0 and (s.get("expires_at") is not None or s.get("grant", {}).get("clock") == "wall"):
        return -1.
    charged = max(wall, anchor["spent"]+(stamp[1]-anchor["tick"])/1e9)
    anchor.update(tick=stamp[1], spent=charged)
    return charged
