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
LEARNING_HAPP = REPO_ROOT / "holochain/happ/velveteen_sync.happ"
LEARNING_HAPP_SHA256 = "18923af484a9383026045c89eae788a895cecaf845d492b732b35d9373050662"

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


def sandbox_command(sandbox_home: Path, *, network_seed: str, admin: int = 8888, app: int = 8889) -> list[str]:
    command = ["hc", "sandbox", "--piped", f"--force-admin-ports={admin}"]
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
        f"--run={app}",
        "--in-process-lair",
        str(LEARNING_HAPP),
        "network",
        "--bootstrap",
        BOOTSTRAP_URL,
        "quic",
        RELAY_URL,
    ]


def issue_token(output_path: Path, *, replace: bool = False, admin: int = 8888, app: int = 8889) -> None:
    checked([
        sys.executable,
        "-m",
        "velveteen",
        "peer",
        "issue-token",
        "--admin-url",
        f"ws://127.0.0.1:{admin}",
        "--app-id",
        "velveteen_network",
        "--output",
        str(output_path),
        "--app-port",
        str(app),
        *(["--replace"] if replace else []),
    ])


def join_peer(identity_path: Path, token_path: Path, *, admin: int = 8888, app: int = 8889) -> dict[str, str]:
    result = checked([
        sys.executable,
        "-m",
        "velveteen",
        "peer",
        "join",
        "--admin-url",
        f"ws://127.0.0.1:{admin}",
        "--app-url",
        f"ws://127.0.0.1:{app}",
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

    happ = LEARNING_HAPP
    digest = hashlib.sha256(happ.read_bytes()).hexdigest()
    if digest != LEARNING_HAPP_SHA256:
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


def run_learning(work: Path, identity: Path, token: Path, local: str, remote: str, log: IO[str], network_seed: str) -> None:
    from threading import Thread
    from urllib.request import Request, urlopen

    from velveteen.dataset import canonical_json, load_prepared_dataset, prepare_dataset
    from velveteen.generations import ActiveModelRegistry, model_identity
    from velveteen.server import LocalHTTPServer, ModelRuntime
    from velveteen.synchronization import SyncPolicy

    seed = REPO_ROOT / "artifacts/seed-run"
    datasets = []
    for label in (platform.system(), "evaluation"):
        source = work / f"{label}.txt"
        source.write_text("\n\n".join(
            f"{label} lesson {index}. A beacon signals a route through the harbour. "
            f"The keeper lights the beacon when the ships come home. "
            f"Ships follow the light towards shelter, and the keeper records the arrival in book {index}."
            for index in range(12)
        ), encoding="utf-8")
        target = work / label
        prepare_dataset(source, target, f"Original harbour lesson fixture: {label}", "CC0-1.0")
        datasets.append(target)

    registry = ActiveModelRegistry(work / "active-learning.json")
    state = registry.initialize(seed, {local, remote}, [load_prepared_dataset(datasets[1]).manifest["dataset_id"]])
    policy = work / "sync-policy.json"
    policy.write_bytes(canonical_json(SyncPolicy.from_registry(state).export()))
    args = [
        sys.executable, "-m", "velveteen", "peer", "run",
        "--admin-url", "ws://127.0.0.1:8888", "--app-url", "ws://127.0.0.1:8889",
        "--app-token-file", str(token), "--identity", str(identity), "--base-run", str(seed),
        "--shared-dir", str(work / "learning-shared"), "--incoming-dir", str(work / "learning-incoming"),
        "--network-status-file", str(work / "learning-status.json"), "--trusted-agent", remote,
        "--active-registry", str(registry.path), "--learning-dataset", str(datasets[0]),
        "--learning-evaluation", str(datasets[1]), "--learning-root", str(work / "learning"),
        "--learning-cooldown", "15", "--poll-interval", "15",
        "--sync-policy", str(policy), "--sync-dir", str(work / "validator-checkpoints"),
    ]
    dashboard = LocalHTTPServer(0, ModelRuntime.load(seed), work / "learning-status.json",
                                model_registry=registry)
    browser_thread = Thread(target=dashboard.serve_forever, daemon=True)
    browser_thread.start()
    def start_learner() -> subprocess.Popen[bytes]:
        return subprocess.Popen(args, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def stop_learner(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                stop_process(process)

    # The observer has its own conductor, keys, app interface, registry and
    # storage. It receives only the pinned public trust policy from the harness.
    observer_root = work / "observer"
    observer_root.mkdir()
    (observer_root / "conductors").mkdir()
    observer_log = (observer_root / "conductor.log").open("w", encoding="utf-8")
    observer_conductor = None
    observer_process = None
    observer_registry = observer_root / "active.json"
    observer_cache = observer_root / "cache"
    observer_key = observer_root / "identity.ed25519"
    observer_token = observer_root / "app.token"
    observer_status = observer_registry.with_suffix(".sync-status.json")
    observer_args = [
        sys.executable, "-m", "velveteen", "peer", "run",
        "--admin-url", "ws://127.0.0.1:8896", "--app-url", "ws://127.0.0.1:8897",
        "--app-token-file", str(observer_token), "--identity", str(observer_key),
        "--shared-dir", str(observer_root / "shared"), "--incoming-dir", str(observer_root / "incoming"),
        "--network-status-file", str(observer_root / "network.json"),
        "--active-registry", str(observer_registry), "--sync-policy", str(policy),
        "--sync-dir", str(observer_cache), "--consume-only", "--sync-rate-kib", "256",
        "--poll-interval", "15",
    ]

    def start_observer() -> subprocess.Popen[bytes]:
        return subprocess.Popen(observer_args, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)

    def await_observer(generation: int, *, interrupt: bool = False) -> dict:
        nonlocal observer_process
        deadline = time.monotonic() + 420
        while time.monotonic() < deadline:
            if observer_process.poll() is not None:
                raise RuntimeError("observer exited before synchronization")
            if interrupt and observer_status.exists():
                status = json.loads(observer_status.read_text())
                if (status.get("status") == "downloading" and status.get("received_bytes", 0) > 262144
                        and status["received_bytes"] < status["total_bytes"]):
                    os.killpg(observer_process.pid, signal.SIGKILL)
                    observer_process.wait(timeout=15)
                    assert not observer_registry.exists() or json.loads(
                        observer_registry.read_text())["active"]["generation"] < generation
                    assert list(observer_cache.glob(".partial-*"))
                    return status
            if observer_registry.exists():
                active = json.loads(observer_registry.read_text())["active"]
                if active["generation"] >= generation:
                    if interrupt:
                        raise AssertionError("checkpoint completed before the test could interrupt it")
                    status = json.loads(observer_status.read_text()) if observer_status.exists() else {}
                    if (status.get("status") in {"synchronized", "current"} and
                            status.get("last_sync_model_id") == active["model_id"]):
                        return active
            time.sleep(0.1 if interrupt else 1)
        raise TimeoutError(f"observer did not synchronize generation {generation}")

    def verify_observer(selected: dict, expected: dict) -> None:
        assert selected["model_id"] == expected["model_id"]
        assert selected["weight_hash"] == expected["weight_hash"]
        assert model_identity(Path(selected["run"]), selected["parent_model_id"])["model_id"] == expected["model_id"]
        observer_http = LocalHTTPServer(0, ModelRuntime.load(Path(selected["run"])), observer_root / "network.json",
                                        model_registry=ActiveModelRegistry(observer_registry))
        thread = Thread(target=observer_http.serve_forever, daemon=True)
        thread.start()
        try:
            request = Request(f"http://127.0.0.1:{observer_http.server_port}/api/generate",
                              data=b'{"prompt":"The beacon","max_new_tokens":1,"seed":17}',
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=30) as response:
                assert json.load(response)["checkpoint_id"] == selected["checkpoint_id"]
        finally:
            observer_http.shutdown()
            thread.join()
            observer_http.server_close()

    process = start_learner()
    restarted = False
    try:
        observer_conductor = start_sandbox_process(
            sandbox_command(observer_root, network_seed=network_seed, admin=8896, app=8897),
            observer_root, observer_log,
        )
        wait_for_port(observer_conductor, 8896)
        wait_for_port(observer_conductor, 8897)
        from velveteen.identity import create_identity

        create_identity(observer_key)
        issue_token(observer_token, admin=8896, app=8897)
        join_peer(observer_key, observer_token, admin=8896, app=8897)
        deadline = time.monotonic() + 1500
        observed = 0
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("continuous learning peer exited")
            state = registry.read()
            for event in state["history"][observed:]:
                accepted = event["model"]
                assert accepted["generation"] == observed + 1
                run = Path(accepted["run"])
                assert model_identity(run, event["from"])["model_id"] == accepted["model_id"]
                request = Request(
                    f"http://127.0.0.1:{dashboard.server_port}/api/generate",
                    data=json.dumps({"prompt": "The beacon", "max_new_tokens": 1, "seed": 17}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(request, timeout=30) as response:
                    answer = json.load(response)
                assert answer["checkpoint_id"] == accepted["checkpoint_id"]
                print(json.dumps({"status": "verified_network_generation", "generation": accepted["generation"],
                                  "model_id": accepted["model_id"], "parent_model_id": event["from"],
                                  "checkpoint_id": accepted["checkpoint_id"], "approvals": event["approvals"]}),
                      flush=True)
                observed += 1
            if observed >= 1 and not restarted:
                pause = registry.path.with_suffix(".paused")
                pause.touch()
                observer_process = start_observer()
                selected = await_observer(1)
                verify_observer(selected, state["history"][selected["generation"] - 1]["model"])
                stop_learner(observer_process)
                observer_process = None
                restarted = True
                pause.unlink()
                print(f"Observer joined without seed weights and went offline at generation {selected['generation']}",
                      flush=True)
            if observed == 3:
                # The observer has no contribution bundles. Remove the validator's
                # managed shared copies only after generation 3 has been reconstructed.
                import shutil

                for directory in (work / "learning-shared", work / "learning-incoming"):
                    shutil.rmtree(directory, ignore_errors=True)
                observer_process = start_observer()
                interrupted = await_observer(3, interrupt=True)
                start = time.monotonic()
                observer_process = start_observer()
                selected = await_observer(3)
                verify_observer(selected, state["active"])
                transfer = json.loads(observer_status.read_text())
                assert transfer["transferred_bytes"] < interrupted["total_bytes"]
                print(json.dumps({"status": "observer_resumed_and_caught_up", "model_id": selected["model_id"],
                                  "partial_bytes": interrupted["received_bytes"],
                                  "total_bytes": interrupted["total_bytes"], "resumed_bytes": transfer["transferred_bytes"],
                                  "seconds_after_restart": round(time.monotonic() - start, 2)}), flush=True)
                stop_learner(observer_process)
                observer_process = None
                observer_registry.unlink()
                observer_status.unlink(missing_ok=True)
                shutil.rmtree(observer_cache)
                observer_process = start_observer()
                selected = await_observer(3)
                verify_observer(selected, state["active"])
                recovery = json.loads(observer_status.read_text())
                result = {"status": "observer_recovered_from_empty_state", "model_id": selected["model_id"],
                          "weight_hash": selected["weight_hash"], "bytes": recovery["transferred_bytes"],
                          "duration_seconds": recovery["duration_seconds"]}
                print(json.dumps(result), flush=True)
                update = checked([
                    sys.executable, "-m", "velveteen", "peer", "contribute-current",
                    "--admin-url", "ws://127.0.0.1:8896", "--app-url", "ws://127.0.0.1:8897",
                    "--app-token-file", str(observer_token), "--identity", str(observer_key),
                    "--registry", str(observer_registry), "--sync-policy", str(policy),
                    "--dataset", str(datasets[0]), "--output", str(observer_root / "first-update"),
                    "--shared-dir", str(observer_root / "shared"), "--steps", "2",
                ])
                manifest = json.loads((observer_root / "first-update" / "manifest.json").read_text())
                assert manifest["parent_checkpoint_id"] == selected["model_id"]
                assert manifest["contribution_id"] in update.stdout
                from velveteen.holochain_bridge import HolochainClient
                validator = HolochainClient(admin_url="ws://127.0.0.1:8888", app_url="ws://127.0.0.1:8889",
                                            token_file=token)
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    if any(row["contribution"]["contribution_id"] == manifest["contribution_id"]
                           for row in validator.list_contributions(selected["model_id"])):
                        break
                    time.sleep(2)
                else:
                    raise TimeoutError("validator did not discover the observer's signed contribution")
                result["observer_contribution"] = manifest["contribution_id"]
                (REPO_ROOT / "artifacts/network-sync-recovery.json").write_text(json.dumps(result, indent=2))
                report = [
                    {"model_id": item["model"]["model_id"], "parent_model_id": item["from"],
                     "weight_hash": item["model"]["weight_hash"]}
                    for item in state["history"]
                ]
                (REPO_ROOT / "artifacts/network-learning-lineage.json").write_text(
                    json.dumps(report, indent=2), encoding="utf-8"
                )
                return
            time.sleep(2)
        raise TimeoutError("three autonomous Holochain generations did not complete")
    finally:
        if observer_process is not None:
            stop_learner(observer_process)
        stop_sandbox_conductor(observer_conductor, observer_root)
        observer_log.close()
        stop_learner(process)
        dashboard.shutdown()
        browser_thread.join()
        dashboard.server_close()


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
        stop_process(peer)
        peer = None
        run_learning(work, identity_path, token_path, registration["agent_id"], str(received["agent_id"]), peer_log, network_seed)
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
