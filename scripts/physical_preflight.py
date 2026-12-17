"""Read-only local prerequisites for a fresh physical-device rehearsal."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SYNC = ROOT / "holochain/happ/velveteen_sync.happ"
SYNC_SHA = "18923af484a9383026045c89eae788a895cecaf845d492b732b35d9373050662"


def command(*args):
    """No shells. Keep diagnostic output, installed app IDs and paths off stdout."""
    try:
        process = subprocess.run(list(args), cwd=ROOT, timeout=15, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, check=True)
        return process.stdout.strip()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ""


def locked_dependencies(system):
    wanted = {"torch": "2.15.0+cpu" if system == "linux" else "2.15.0",
              "numpy": "2.5.5", "safetensors": "0.8.0", "cryptography": "51.0.1"}
    try:
        return all(version(package) == expected for package, expected in wanted.items())
    except PackageNotFoundError:
        return False


def safe_destination(path):
    """Require a new directory below the checkout's ignored work tree. Create nothing."""
    base = ROOT / "work"
    path = path.absolute()
    if (path == base or not path.is_relative_to(base) or ".." in path.parts
            or path.exists() or path.is_symlink() or base.is_symlink()):
        return False
    while path != ROOT:
        if path.is_symlink() or path.exists() and not path.is_dir():
            return False
        path = path.parent
    return True


def verified_bundle(path, expected):
    try:
        if path.is_symlink() or not path.is_file() or not 1 <= path.stat().st_size <= 128 * 1024**2:
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == expected
    except OSError:
        return False


def preflight(args):
    machine = platform.machine().lower()
    target = {"linux": "x86_64", "darwin": "arm64"}.get(sys.platform)
    host = {"linux": "linux-x86_64", "darwin": "macos-arm64"}.get(sys.platform)
    if machine != target:
        host = None
    try:
        module = ROOT / "holochain/client/node_modules/@holochain/client/package.json"
        client_ok = json.loads(module.read_text())["version"] == "0.21.0"
    except (ValueError, KeyError, TypeError, OSError):
        client_ok = False
    node = re.fullmatch(r"v(\d+)\.\d+\.\d+", command("node", "--version"))
    checks = {
        "native_target": host is not None and args.expect in (None, host),
        "python_3_12": sys.version_info[:2] == (3, 12),
        "locked_runtime": locked_dependencies(sys.platform),
        "node_22_or_newer": bool(node and int(node[1]) >= 22),
        "local_client_0_21_0": client_ok,
        "hc_0_7_2": "holochain_cli 0.7.2" in command("hc", "--version").splitlines(),
        "conductor_0_7_2": "holochain 0.7.2" in command("holochain", "--version").splitlines(),
        "pinned_happ": verified_bundle(args.happ or SYNC, args.sha256 or SYNC_SHA),
        "unused_destination": safe_destination(args.destination),
    }
    root = ROOT / "work" if (ROOT / "work").is_dir() else ROOT
    checks["scratch_writable"] = os.access(root, os.W_OK | os.X_OK)
    checks["free_space_budget"] = shutil.disk_usage(root).free >= args.min_disk_mib * 1024**2
    if args.admin_port:
        installed = command("node", "holochain/client/check-apps.mjs", str(args.admin_port))
        checks["requested_local_app_enabled"] = f"{args.app_id} enabled" in installed.splitlines()
    return {"target": host or "unsupported", "checks": checks, "ready": all(checks.values()),
            "scope": "local_prerequisites_only", "independent_device_verified": False}


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--destination", type=Path, required=True, help="unused path under work/")
    cli.add_argument("--expect", choices=["linux-x86_64", "macos-arm64"])
    cli.add_argument("--min-disk-mib", type=int, default=4096,
                     help="local scratch-space check only, default 4096")
    cli.add_argument("--happ", type=Path, help="optional isolated bundle, requires --sha256")
    cli.add_argument("--sha256", help="previously authorized bundle digest in lowercase hex")
    cli.add_argument("--admin-port", type=int, help="optionally check an isolated local conductor")
    cli.add_argument("--app-id", help="exact enabled experimental app ID, requires --admin-port")
    args = cli.parse_args(argv)
    if (args.happ is None) != (args.sha256 is None) or (
            args.sha256 is not None and not re.fullmatch(r"[a-f0-9]{64}", args.sha256)):
        cli.error("supply --happ together with an authorized SHA-256 digest")
    if (args.admin_port is None) != (args.app_id is None) or args.admin_port is not None and (
            not 1 <= args.admin_port <= 65535 or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", args.app_id)):
        cli.error("a valid local port and exact installed app ID are required together")
    if not 1 <= args.min_disk_mib <= 2**31:
        cli.error("invalid scratch-space budget")
    return args


if __name__ == "__main__":
    report = preflight(parse())
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["ready"] else 1)
