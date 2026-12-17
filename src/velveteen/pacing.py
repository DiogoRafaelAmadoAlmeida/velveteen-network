"""Local contribution pacing. The caller owns consent and interruptible waits."""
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
    load_per_cpu: float | None = None
    cpu_ticks: tuple[int, int] | None = None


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


def _cpu_ticks():
    # Linux load averages include tasks blocked on I/O and trail a finished
    # workload. Check spare capacity over the actual round when available.
    try:
        with Path("/proc/stat").open(encoding="ascii") as stream:
            row = stream.readline().split()
        if len(row) >= 5 and row[0] == "cpu":
            ticks = [int(value) for value in row[1:9]]  # excludes double-counted guest times
            return sum(ticks), ticks[3]
    except (OSError, ValueError):
        pass
    return None


def sample_resources() -> ResourceSample:
    """Best-effort local readings without a monitor process or network access."""
    try:
        temperature = resources.temperature()
    except (OSError, ValueError):
        temperature = None
    try:
        cpus = os.cpu_count()
        load = os.getloadavg()[0] / cpus if cpus else None
    except (AttributeError, OSError):
        load = None
    return ResourceSample(temperature, _available_mib(), load, _cpu_ticks())


def _known(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


class AdaptivePacer:
    """One local session. Timings are seconds, storage_fraction is budget used.

    Record both timings only after successful publication. At a blocked
    decision, wait interruptibly for delay seconds and sample again before
    starting work. No peer receives measurements or a scheduling directive.
    """

    def __init__(self, *, sample=sample_resources, clock=time.monotonic, thermal_limit=90.0):
        if not _known(thermal_limit) or not 40 <= thermal_limit <= 110:
            raise ValueError("invalid CPU temperature limit")
        self._sample, self._clock, self._thermal_limit = sample, clock, thermal_limit
        self._training = self._publication = 0.0
        self._observed = False
        self._blocked_until = self._pressure_until = -math.inf
        self._pressure_since = self._penalty = 0.0
        self._block_reason = ""
        self._previous_ticks = None

    def observe(self, training_seconds: float, publication_seconds: float) -> None:
        """Half-weight the latest round so slow publications apply backpressure promptly."""
        if not _known(training_seconds) or not _known(publication_seconds):
            raise ValueError("expected finite nonnegative round timings")
        if self._observed:
            training_seconds = .5 * self._training + .5 * training_seconds
            publication_seconds = .5 * self._publication + .5 * publication_seconds
        self._training, self._publication = training_seconds, publication_seconds
        self._observed = True

    def decision(self, *, storage_fraction: float = 0.0) -> Pace:
        if not _known(storage_fraction):
            raise ValueError("invalid local storage fraction")
        state = self._sample()
        now = self._clock()
        temp, memory, load = state.temperature_c, state.available_mib, state.load_per_cpu
        busy = _known(load) and load >= 1.25
        if state.cpu_ticks is not None and self._previous_ticks is not None:
            elapsed = state.cpu_ticks[0] - self._previous_ticks[0]
            idle = state.cpu_ticks[1] - self._previous_ticks[1]
            if elapsed > 0 and 0 <= idle <= elapsed:
                busy = idle / elapsed < (.20 if busy else .10)
        self._previous_ticks = state.cpu_ticks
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

        # Fast rounds rest for a few seconds. Slow Holochain publications
        # carry an additional delay even when training took very little time.
        rest = self._training * .125
        publication = max(0.0, self._publication - .5) * 1.5
        delay = 2.0 + rest + publication
        reason = "Normal training cooldown"
        if publication > rest:
            reason = "Slow Holochain publication"
        elif rest >= 2:
            reason = "Longer training round"

        pressure = None
        if _known(temp) and temp >= self._thermal_limit - 10:
            pressure = "High CPU temperature"
        elif _known(memory) and memory < 1536:
            pressure = "Low available memory"
        elif storage_fraction >= .85:
            pressure = "Local storage nearly full"
        elif busy:
            pressure = "High CPU load"

        # Use elapsed time, not polling frequency. Repeated pressure ramps
        # the added rest from 8 to 24 seconds, then decays after recovery.
        if pressure:
            if now >= self._pressure_until:
                self._pressure_since = now
            self._penalty = 8.0 + min(16.0, (now - self._pressure_since) / 2)
            self._pressure_until = now + 45.0
        if now < self._pressure_until:
            delay += self._penalty * (self._pressure_until - now) / 45.0
            reason = pressure or "Recovering from resource pressure"
        return Pace(round(min(delay, 120.0), 2), reason, False)
