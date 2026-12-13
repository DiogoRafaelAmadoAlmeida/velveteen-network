from __future__ import annotations

import hashlib
import json
import os
import platform
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import IO


REPO_ROOT = Path(__file__).resolve().parents[2]
BOOTSTRAP_URL = "https://dev-test-bootstrap2.holochain.org/"
RELAY_URL = "https://use1-1.relay.n0.iroh-canary.iroh.link./"
HAPP_SHA256 = "09d49f70a66ae6ce7bc0845693950b565d099b0398868374b75eb18ee1525d7c"
CONDUCTOR_PASSPHRASE = secrets.token_urlsafe(32)


def checked(args: list[str], *, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, cwd=cwd, text=True, capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {args[0]} {args[1]}\n"
            f"stderr:\n{result.stderr[-3000:]}"
        )
    return result


def write_passphrase(process: subprocess.Popen[bytes]) -> None:
    if process.stdin is None:
        raise RuntimeError("could not provide the temporary sandbox passphrase")
    process.stdin.write(CONDUCTOR_PASSPHRASE.encode("utf-8"))
    process.stdin.close()


def start_sandbox_process(args: list[str], cwd: Path, log: IO[str]) -> subprocess.Popen[bytes]:
    process = subprocess.Popen(
        args,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    write_passphrase(process)
    return process


def stop_process(process: subprocess.Popen[bytes] | None) -> None:
    if process is None:
        return
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def sandbox_conductor_pids(sandbox_home: Path, *, diagnose: bool = False) -> list[int]:
    result = checked(["ps", "-axww", "-o", "pid=,command="])
    conductor_root = (sandbox_home / "conductors").resolve()
    pids: list[int] = []
    holochain_commands: list[str] = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        if "holochain" in parts[1].lower():
            holochain_commands.append(parts[1])
        command, separator, config = parts[1].partition(" --config-path ")
        if not separator or not Path(config).resolve().is_relative_to(conductor_root):
            continue
        executable = Path(command.split(maxsplit=1)[0]).name.lower()
        if executable == "holochain":
            pids.append(int(parts[0]))
    if diagnose and not pids:
        print(
            "No Holochain process matched the sandbox path; visible Holochain commands: "
            + repr(holochain_commands),
            file=sys.stderr,
            flush=True,
        )
    return pids


def stop_sandbox_conductor(process: subprocess.Popen[bytes] | None, sandbox_home: Path) -> None:
    # hc sandbox can return while its Holochain child continues in a separate session.
    stop_process(process)
    pids = sandbox_conductor_pids(sandbox_home, diagnose=True)
    print(f"Stopping sandbox conductor process IDs: {pids}", flush=True)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        pids = sandbox_conductor_pids(sandbox_home)
        if not pids:
            return
        time.sleep(0.25)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and sandbox_conductor_pids(sandbox_home):
        time.sleep(0.25)


def wait_for_port(process: subprocess.Popen[bytes], port: int, timeout: int = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Holochain sandbox exited before port {port} opened")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"Holochain sandbox did not open port {port} within {timeout}s")


def wait_for_shutdown_ports(timeout: int = 30) -> None:
    deadline = time.monotonic() + timeout
    while True:
        occupied = []
        for port in (8888, 8889):
            for host in ("127.0.0.1", "::1"):
                try:
                    with socket.create_connection((host, port), timeout=1):
                        occupied.append(f"{host}:{port}")
                except OSError:
                    continue
        if not occupied:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Conductor listeners still occupied after shutdown: {', '.join(occupied)}")
        time.sleep(0.25)


def sandbox_command(sandbox_home: Path, *, network_seed: str) -> list[str]:
    command = ["hc", "sandbox", "--piped", "--force-admin-ports=8888"]
    return command + [
        "generate",
        "--app-id",
        "velveteen_network",
        "--network-seed",
        network_seed,
        "--root",
        str(sandbox_home / "conductors"),
        "--directories",
        "local",
        "--run=8889",
        "--in-process-lair",
        str(REPO_ROOT / "holochain/happ/velveteen_network.happ"),
        "network",
        "--bootstrap",
        BOOTSTRAP_URL,
        "quic",
        RELAY_URL,
    ]


def issue_token(output_path: Path, *, replace: bool = False) -> None:
    checked([
        sys.executable,
        "-m",
        "velveteen",
        "peer",
        "issue-token",
        "--admin-url",
        "ws://127.0.0.1:8888",
        "--app-id",
        "velveteen_network",
        "--output",
        str(output_path),
        "--app-port",
        "8889",
        *(["--replace"] if replace else []),
    ])


def join_peer(identity_path: Path, token_path: Path) -> dict[str, str]:
    result = checked([
        sys.executable,
        "-m",
        "velveteen",
        "peer",
        "join",
        "--admin-url",
        "ws://127.0.0.1:8888",
        "--app-url",
        "ws://127.0.0.1:8889",
        "--app-token-file",
        str(token_path),
        "--identity",
        str(identity_path),
    ])
    value = json.loads(result.stdout)
    if not isinstance(value, dict) or not all(
        isinstance(value.get(key), str)
        for key in ("agent_id", "holochain_agent_pubkey", "action_hash")
    ):
        raise RuntimeError("Holochain peer registration returned incomplete identity data")
    return value


def check_runtime() -> str:
    machine = platform.machine().lower()
    if sys.platform == "darwin":
        if machine != "arm64":
            raise RuntimeError(f"native Apple Silicon runner required; got {machine}")
        expected_torch = "2.15.0"
    elif sys.platform == "linux":
        if machine not in {"x86_64", "amd64"}:
            raise RuntimeError(f"Linux x86_64 runner required; got {machine}")
        expected_torch = "2.15.0+cpu"
    else:
        raise RuntimeError(f"unsupported test platform: {sys.platform}/{machine}")

    import torch

    if torch.__version__ != expected_torch:
        raise RuntimeError(f"platform marker selected torch {torch.__version__}, expected {expected_torch}")
    for binary in ("hc", "holochain"):
        result = checked([binary, "--version"])
        version = result.stdout + result.stderr
        if "0.7.2" not in version:
            raise RuntimeError(f"{binary} 0.7.2 is required; got {version.strip()}")

    happ = REPO_ROOT / "holochain/happ/velveteen_network.happ"
    digest = hashlib.sha256(happ.read_bytes()).hexdigest()
    if digest != HAPP_SHA256:
        raise RuntimeError(f"unexpected Velveteen hApp SHA-256: {digest}")
    return expected_torch


def make_contribution(work: Path, identity: Path, token: Path) -> Path:
    base_run = REPO_ROOT / "artifacts/seed-run"
    if not (base_run / "latest.json").is_file():
        raise RuntimeError("the shared seed checkpoint archive was not installed")
    # Exercise checkpoint loading and inference before training begins.
    checked([
        sys.executable,
        "-m",
        "velveteen",
        "generate",
        "--run",
        str(base_run),
        "--prompt",
        "Velveteen",
        "--max-new-tokens",
        "1",
        "--seed",
        "17",
    ])

    dataset = work / "prepared-dataset"
    checked([
        sys.executable,
        "-m",
        "velveteen",
        "prepare-dataset",
        str(REPO_ROOT / "data/examples/seed.txt"),
        str(dataset),
        "--source",
        "Velveteen original seed fixture",
        "--license",
        "CC0-1.0",
        "--seed",
        "17",
    ])

    contribution = work / "contribution"
    checked([
        sys.executable,
        "-m",
        "velveteen",
        "contribute",
        "--base-run",
        str(base_run),
        "--dataset",
        str(dataset),
        "--identity",
        str(identity),
        "--output",
        str(contribution),
        "--name",
        f"ci-{platform.system().lower()}-{platform.machine().lower()}",
        "--steps",
        "1",
        "--batch-size",
        "1",
        "--warmup-steps",
        "1",
        "--eval-interval",
        "1",
        "--eval-batches",
        "1",
        "--checkpoint-interval",
        "1",
        "--seed",
        "17",
        "--num-threads",
        "1",
    ])
    checked([
        sys.executable,
        "-m",
        "velveteen",
        "peer",
        "publish",
        "--admin-url",
        "ws://127.0.0.1:8888",
        "--app-url",
        "ws://127.0.0.1:8889",
        "--app-token-file",
        str(token),
        "--bundle",
        str(contribution),
        "--base-run",
        str(base_run),
        "--identity",
        str(identity),
        "--shared-dir",
        str(work / "shared-bundles"),
    ])
    return contribution


def main() -> int:
    torch_version = check_runtime()
    network_seed = os.environ.get("VELVETEEN_E2E_NETWORK_SEED", "").strip()
    if not network_seed:
        raise RuntimeError("VELVETEEN_E2E_NETWORK_SEED must be shared by the Linux and macOS jobs")

    work = Path(tempfile.mkdtemp(prefix="velveteen-native-peer-e2e-"))
    (work / "agents").mkdir()
    sandbox_home = work / "holochain-sandbox"
    sandbox_home.mkdir()
    (sandbox_home / "conductors").mkdir()
    conductor_log_path = work / "conductor.log"
    peer_log_path = work / "peer.log"
    conductor_log = conductor_log_path.open("w", encoding="utf-8")
    peer_log = peer_log_path.open("w", encoding="utf-8")
    conductor: subprocess.Popen[bytes] | None = None
    peer: subprocess.Popen[bytes] | None = None
    succeeded = False

    try:
        conductor = start_sandbox_process(
            sandbox_command(sandbox_home, network_seed=network_seed),
            sandbox_home,
            conductor_log,
        )
        wait_for_port(conductor, 8888)
        wait_for_port(conductor, 8889)

        identity_path = work / "agents" / "local-agent.ed25519"
        checked([
            sys.executable,
            "-m",
            "velveteen",
            "identity",
            "create",
            "--output",
            str(identity_path),
        ])
        token_path = work / "holochain.token"
        issue_token(token_path)
        registration = join_peer(identity_path, token_path)
        identity_digest = hashlib.sha256(identity_path.read_bytes()).digest()
        stop_sandbox_conductor(conductor, sandbox_home)
        wait_for_shutdown_ports()
        conductor = start_sandbox_process(
            ["hc", "sandbox", "--piped", "--force-admin-ports=8888", "run", "--all"],
            sandbox_home,
            conductor_log,
        )
        wait_for_port(conductor, 8888)
        wait_for_port(conductor, 8889)
        from velveteen.holochain_bridge import HolochainClient
        from velveteen.peer_transport import peer_registration_status

        client_settings = {
            "admin_url": "ws://127.0.0.1:8888",
            "app_url": "ws://127.0.0.1:8889",
            "token_file": token_path,
        }
        try:
            HolochainClient(**client_settings).local_agent_pubkey()
        except RuntimeError as error:
            if "InvalidTokenError" not in str(error):
                raise
        else:
            raise RuntimeError("The token from before restart was unexpectedly accepted")
        issue_token(token_path, replace=True)
        restored = peer_registration_status(
            identity_path=identity_path,
            holochain=HolochainClient(**client_settings),
        )
        if restored != {
            "status": "connected",
            "agent_id": registration["agent_id"],
            "holochain_agent_pubkey": registration["holochain_agent_pubkey"],
        } or hashlib.sha256(identity_path.read_bytes()).digest() != identity_digest:
            raise RuntimeError("The saved Holochain registration or signing identity changed after restart")
        print("Verified restored app interface, saved registration, and renewed authentication", flush=True)

        contribution = make_contribution(work, identity_path, token_path)
        local_manifest = json.loads((contribution / "manifest.json").read_text(encoding="utf-8"))
        peer_args = [
            sys.executable,
            "-m",
            "velveteen",
            "peer",
            "run",
            "--admin-url",
            "ws://127.0.0.1:8888",
            "--app-url",
            "ws://127.0.0.1:8889",
            "--app-token-file",
            str(token_path),
            "--identity",
            str(identity_path),
            "--base-run",
            str(REPO_ROOT / "artifacts/seed-run"),
            "--shared-dir",
            str(work / "shared-bundles"),
            "--incoming-dir",
            str(work / "incoming-bundles"),
            "--network-status-file",
            str(work / "network-status.json"),
            "--poll-interval",
            "15",
            "--open-network",
        ]
        peer = subprocess.Popen(
            peer_args,
            cwd=REPO_ROOT,
            stdout=peer_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        incoming = work / "incoming-bundles"
        deadline = time.monotonic() + 15 * 60
        received: dict[str, object] | None = None
        local_acknowledged = False
        while time.monotonic() < deadline:
            if peer.poll() is not None:
                raise RuntimeError("Velveteen peer service exited before a remote contribution arrived")
            if (work / "peer.log").exists():
                peer_log.flush()
                for line in peer_log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if (isinstance(event, dict)
                            and event.get("status") == "p2p_transfer_acknowledged"
                            and event.get("contribution_id") == local_manifest.get("contribution_id")):
                        local_acknowledged = True
                        break
            if incoming.is_dir():
                for bundle_dir in incoming.iterdir():
                    if not bundle_dir.is_dir() or bundle_dir.name.startswith("."):
                        continue
                    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
                    if manifest.get("agent_id") == local_manifest.get("agent_id"):
                        continue
                    from velveteen.peer_transport import _bundle_manifest

                    verified = _bundle_manifest(bundle_dir, verify_delta=True)
                    if verified["parent_checkpoint_id"] != local_manifest["parent_checkpoint_id"]:
                        raise RuntimeError("received signed update does not share the test base checkpoint")
                    received = {
                        "contribution_id": verified["contribution_id"],
                        "agent_id": verified["agent_id"],
                    }
                    break
            if received is not None and local_acknowledged:
                break
            time.sleep(5)

        if received is None:
            raise TimeoutError("no signed contribution arrived from the other platform within 15 minutes")
        if not local_acknowledged:
            raise TimeoutError("the other platform did not acknowledge the locally published contribution within 15 minutes")

        print(json.dumps({
            "status": "linux_macos_holochain_exchange_verified",
            "local_platform": platform.platform(),
            "local_agent_id": registration["agent_id"],
            "remote_agent_id": received["agent_id"],
            "received_contribution_id": received["contribution_id"],
            "local_contribution_acknowledged": local_acknowledged,
            "torch": torch_version,
        }, sort_keys=True))
        succeeded = True
        return 0
    finally:
        stop_process(peer)
        stop_sandbox_conductor(conductor, sandbox_home)
        peer_log.close()
        conductor_log.close()
        for path in (peer_log_path, conductor_log_path):
            if path.exists():
                tail = path.read_text(encoding="utf-8", errors="replace").splitlines()[-60:]
                if tail and not succeeded and path == peer_log_path:
                    print("--- Velveteen peer log (last 60 lines) ---", file=sys.stderr)
                    print("\n".join(tail), file=sys.stderr)
                if tail and not succeeded and path == conductor_log_path:
                    print("--- Holochain conductor log (last 60 lines) ---", file=sys.stderr)
                    print("\n".join(tail), file=sys.stderr)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"native peer exchange test failed: {error}", file=sys.stderr)
        raise
