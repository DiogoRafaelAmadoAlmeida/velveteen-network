"""Local capacity for the dashboard's weight limits. No readings leave the device."""
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .parallel_worker import GIB, MIB


@lru_cache(maxsize=1)
def _physical_bytes():
    try:
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and size > 0:
            return pages * size
    except (AttributeError, OSError, ValueError):
        pass
    try:
        if sys.platform == "darwin":
            return int(subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "hw.memsize"], stderr=subprocess.DEVNULL, timeout=2))
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                _, amount, unit = line.split()
                return int(amount) * 1024 if unit == "kB" else 0
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return 0


def _cgroup_limit(proc=Path("/proc/self/cgroup"), root=Path("/sys/fs/cgroup")):
    """Include finite parent limits, including a container's own cgroup mount root."""
    try:
        rows = proc.read_text().splitlines()
    except (OSError, ValueError):
        rows = ["0::/"]
    limits = []
    for row in rows:
        fields = row.split(":", 2)
        if len(fields) != 3:
            continue
        _, controllers, group = fields
        if not controllers:
            directory, name = root, "memory.max"
        elif "memory" in controllers.split(","):
            directory, name = root / "memory", "memory.limit_in_bytes"
        else:
            continue
        parts = Path(group.lstrip("/")).parts
        for part in ("", *parts):
            if part == "..":
                break
            directory /= part
            try:
                limit = int((directory / name).read_text())
                if limit >= 0:
                    limits.append(limit)
            except (OSError, ValueError):  # missing controller or unlimited ("max")
                pass
    return min(limits, default=None)


def memory_max_mib():
    total = _physical_bytes()
    if sys.platform == "linux":
        # Linux excludes firmware and kernel reservations from physical pages.
        # Estimate nominal whole GiB before applying the exact process ceiling.
        if total >= GIB:
            total = ((total + GIB - 1) // GIB) * GIB
        limit = _cgroup_limit()
        if limit is not None:
            total = min(total, limit)
    return max(0, total // MIB)


def storage_max_gib(root, used):
    """An allowance includes weights already on this specific filesystem."""
    try:
        return (shutil.disk_usage(root).free + used) // GIB
    except OSError:
        return 0


def memory_choices(maximum):
    """Offer 2 GiB steps, ending at the exact machine limit even below one step."""
    return [*range(2048, maximum, 2048), maximum] if maximum > 0 else []


def storage_choices(maximum, current):
    """Offer powers of two plus the exact disk maximum and any valid custom setting."""
    if maximum <= 0:
        return []
    values = {maximum}
    if 0 < current <= maximum:
        values.add(current)
    first = 1
    while first <= maximum:
        values.add(first)
        first *= 2
    return sorted(values)
