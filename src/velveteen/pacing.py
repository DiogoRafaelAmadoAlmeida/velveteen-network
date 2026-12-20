"""Local resource checks for continuous training. Only a hard limit delays a round."""
from dataclasses import dataclass
import math
import os
from pathlib import Path
import time

from . import resources


@dataclass(frozen=True)
class ResourceSample:
    temperature_c: float | None = None
    available_mib: float | None = None


@dataclass(frozen=True)
class Pace:
    delay: float
    reason: str
    blocked: bool


def _available_mib():
    # Linux's MemAvailable includes reclaimable cache. Other Unix systems
    # may expose available physical pages through sysconf, or neither.
    try:
        with Path("/proc/meminfo").open(encoding="ascii") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    _, amount, unit = line.split()
                    return int(amount) / 1024 if unit == "kB" else None
    except (OSError, ValueError):
        pass
    try:
        pages, size = os.sysconf("SC_AVPHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        if pages >= 0 and size > 0:
            return pages * size / 1024**2
    except (AttributeError, OSError, ValueError):
        pass
    return None


def sample_resources() -> ResourceSample:
    """Best-effort local readings without a monitor process or network access."""
    try:
        temperature = resources.temperature()
    except (OSError, ValueError):
        temperature = None
    return ResourceSample(temperature, _available_mib())


def _known(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


class AdaptivePacer:
    """Recheck safety limits before each round, without a post-upload timer."""

    def __init__(self, *, sample=sample_resources, clock=time.monotonic, thermal_limit=90.0):
        if not _known(thermal_limit) or not 40 <= thermal_limit <= 110:
            raise ValueError("invalid CPU temperature limit")
        self._sample, self._clock, self._thermal_limit = sample, clock, thermal_limit
        self._blocked_until = -math.inf
        self._block_reason = ""

    def decision(self, *, storage_fraction: float = 0.0) -> Pace:
        if not _known(storage_fraction):
            raise ValueError("invalid local storage fraction")
        state = self._sample()
        now = self._clock()
        temp, memory = state.temperature_c, state.available_mib
        critical = None
        if _known(temp) and temp >= self._thermal_limit:
            critical = "CPU temperature limit reached"
        elif _known(memory) and memory < 512:
            critical = "Too little available memory"
        elif storage_fraction >= 1:
            critical = "Local storage budget exhausted"

        # A short lockout after a measured hazard prevents rapid restarts.
        # A missing sensor alone can neither trigger nor extend the lockout.
        if critical:
            self._blocked_until, self._block_reason = now + 30.0, critical
        if now < self._blocked_until:
            return Pace(max(1.0, self._blocked_until - now), self._block_reason, True)

        return Pace(0.0, "", False)
