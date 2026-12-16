"""Read exposed CPU temperature sensors without installing a privileged service."""
from pathlib import Path


def temperature():
    values = []
    for path in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (path/"name").read_text().strip() not in {"coretemp", "k10temp", "cpu_thermal"}:
                continue
            values.extend(int(p.read_text()) / 1000 for p in path.glob("temp*_input"))
        except (ValueError, OSError):
            continue
    return max(values, default=None)
