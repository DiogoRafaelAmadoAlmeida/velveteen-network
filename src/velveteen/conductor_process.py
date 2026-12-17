"""Identify a Holochain process without interpreting its paths in our checkout."""
from pathlib import Path
import re


def conductor_config(pid: str, command: str) -> Path | None:
    prefix, flag, value = command.partition(" --config-path ")
    if not pid.isdecimal() or int(pid) <= 1 or not flag or not value:
        return None
    # hc sandbox 0.7.2 supplies these options before the config path.
    # Do not split executable or config paths on spaces.
    executable, separator, options = prefix.partition(" --")
    if executable != "holochain" and not (executable.startswith("/") and executable.endswith("/holochain")):
        return None
    if separator and not re.fullmatch(r"piped --structured=\w+", options):
        return None
    config = Path(value)
    if config.name != "conductor-config.yaml":
        return None
    try:
        if not config.is_absolute():
            # Different installations often use the same relative sandbox name.
            # If we cannot establish the process's own cwd, leave it alone.
            cwd = (Path("/proc") / pid / "cwd").resolve(strict=True)
            config = cwd / config
        path = config.resolve(strict=True)
        return path if path.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None
