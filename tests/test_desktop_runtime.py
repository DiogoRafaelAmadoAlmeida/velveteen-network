"""Desktop protocol and isolation tests. No participant network or real keys."""
import io
import json
import os
from pathlib import Path
import queue
import re
import signal
import subprocess
from types import SimpleNamespace

import pytest

from desktop import runtime


@pytest.fixture
def supervisor(tmp_path, monkeypatch):
    payload = tmp_path / "Velveteen App"
    home = tmp_path / "Private profile"
    home.mkdir(mode=0o700)
    (payload / "bin").mkdir(parents=True)
    for name in ("hc", "holochain", "node"):
        (payload / "bin" / name).touch(mode=0o700)
    for bundle in ("holochain/happ/velveteen_network.happ", "holochain/happ/velveteen_sync.happ"):
        (payload / bundle).parent.mkdir(parents=True, exist_ok=True)
        (payload / bundle).write_bytes((Path(__file__).resolve().parents[1] / bundle).read_bytes())
    monkeypatch.setattr(runtime, "PAYLOAD", payload)
    monkeypatch.setenv("NODE_OPTIONS", "do-not-inherit")
    monkeypatch.setenv("PYTHONPATH", "/other/checkout")
    monkeypatch.setenv("SSL_CERT_FILE", "/other/roots")
    monkeypatch.setenv("SSL_CERT_DIR", "/other/trust")
    monkeypatch.setattr(runtime, "available_port", lambda port=0: port or 12457)
    original_umask = os.umask(0o077)
    try:
        yield runtime.Runtime(home.resolve(), queue.SimpleQueue())
    finally:
        os.umask(original_umask)


def fake_sandbox(supervisor, monkeypatch):
    calls = []

    def spawn(args, **options):
        calls.append((args, options))
        if "generate" in args:
            directory = supervisor.network / "local"
            directory.mkdir()
            (directory / "conductor-config.yaml").touch()
            (supervisor.data / ".hc").write_text(f"{directory}\n")
        if "--config-path" in args:
            return b"12458"

    monkeypatch.setattr(supervisor, "spawn", spawn)
    return calls


def test_local_start_uses_packaged_datasets_and_waits_for_verified_health(supervisor, monkeypatch):
    calls = fake_sandbox(supervisor, monkeypatch)
    checks = iter([{}, {"status": "ready", "training_available": True, "pilot": {"status": "evolving"}}])
    monkeypatch.setattr(runtime, "api", lambda port, route: next(checks))
    assert supervisor.start("local") == "http://127.0.0.1:12457/"
    assert len(calls) == 1
    args, options = calls[0]
    assert "serve" in args and "--admin-url" not in args and "--app-token-file" not in args
    for option, name in (("--run", "seed-run"), ("--contribute-dataset", "datasets/train"),
                         ("--evaluation-dataset", "datasets/evaluation")):
        assert args[args.index(option) + 1] == runtime.PAYLOAD / name
    assert args[args.index("--evolution-dir") + 1] == supervisor.evolution
    assert "--internet-education" in args and "--discover-books" in args and "--experts" in args
    assert not supervisor.network.exists() and not (supervisor.data / ".hc").exists()
    assert "NODE_OPTIONS" not in supervisor.env and supervisor.env["PYTHONPATH"] == str(runtime.PAYLOAD / "src")
    assert supervisor.env["SSL_CERT_FILE"] == str(runtime.PAYLOAD / "python/certifi.pem")
    assert "SSL_CERT_DIR" not in supervisor.env
    assert re.fullmatch(options["marker"], b"Velveteen dashboard: http://127.0.0.1:12457")


def test_sharing_keeps_saved_identity_sandbox_and_loopback_interfaces(supervisor, monkeypatch):
    calls = fake_sandbox(supervisor, monkeypatch)
    supervisor.prepare_identity()
    key = supervisor.identity.read_bytes()
    first = supervisor.start_network()
    supervisor.prepare_identity()
    assert first == supervisor.start_network()
    assert supervisor.identity.read_bytes() == key
    assert supervisor.identity.stat().st_mode & 0o077 == 0
    secret = supervisor.network / "passphrase"
    assert secret.stat().st_mode & 0o077 == 0 and len(secret.read_bytes()) == 64
    generated = [args for args, _ in calls if "generate" in args]
    assert len(generated) == 1 and "--run" not in generated[0]
    assert generated[0][generated[0].index("--root") + 1] == supervisor.network
    assert generated[0][-5:] == ["network", "--bootstrap", runtime.NETWORK[1], "quic", runtime.NETWORK[2]]
    launches = [(args, options) for args, options in calls if "--config-path" in args]
    assert len(launches) == 2 and launches[0] == launches[1]
    command, options = launches[0]
    assert command[0] == runtime.PAYLOAD / "bin/holochain"
    assert command[-1] == supervisor.network / "local/conductor-config.yaml"
    assert options["secret"] == secret.read_bytes() and secret.read_text() not in str(calls[0][0])
    assert [args.count("--replace") for args, _ in calls if "issue-token" in args] == [1, 1]
    peer = calls[-1][0]
    assert "--open-network" in peer and "--evolution" in peer and "--experts" in peer
    assert "ws://127.0.0.1:12457" in first and "ws://127.0.0.1:12458" in first
    assert "--conductor-passphrase-file" not in first
    assert all(value in peer for value in first)


@pytest.mark.parametrize("damage", ["marker", "secret", "link", "port", "missing", "happ"])
def test_damaged_or_occupied_sandbox_never_starts_another_conductor(supervisor, monkeypatch, damage):
    calls = fake_sandbox(supervisor, monkeypatch)
    supervisor.start_network()
    calls.clear()
    marker = supervisor.data / ".hc"
    if damage == "marker":
        marker.write_text(str(supervisor.data.parent / "another checkout") + "\n")
    elif damage == "secret":
        (supervisor.network / "passphrase").chmod(0o644)
    elif damage == "link":
        config = supervisor.network / "local/conductor-config.yaml"
        config.unlink()
        config.symlink_to(marker)
    elif damage == "port":
        def busy(port):
            raise OSError("address in use")
        monkeypatch.setattr(runtime, "available_port", busy)
    elif damage == "missing":
        marker.unlink()
    elif damage == "happ":
        (runtime.PAYLOAD / "holochain/happ/velveteen_network.happ").write_bytes(b"corrupt")
    with pytest.raises((ValueError, OSError)):
        supervisor.start_network()
    assert not calls


def test_missing_identity_does_not_replace_a_saved_key(supervisor):
    supervisor.evolution.mkdir()
    with pytest.raises(ValueError, match="missing existing"):
        supervisor.prepare_identity()
    assert not supervisor.identity.exists()


def test_shutdown_requests_stop_and_targets_only_live_owned_groups(supervisor, monkeypatch):
    calls = []

    def api(port, route, body=None):
        calls.append((route, body))
        return {"job": {"status": "running" if len(calls) == 1 else "cancelled", "id": "123"}}

    monkeypatch.setattr(runtime, "api", api)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    supervisor.web_port = 12567
    supervisor.children = [SimpleNamespace(pid=i, poll=lambda i=i: 0 if i == 2 else None,
                                            wait=lambda **kw: 0) for i in (1, 2, 3)]
    supervisor.close()
    supervisor.close()
    assert calls == [("/api/training", None), ("/api/training/stop", {"job_id": "123"}),
                     ("/api/training", None), (3, signal.SIGINT), (1, signal.SIGINT)]


def test_switch_interrupts_startup_and_eof_ends_consent(supervisor):
    stream = io.BytesIO(b'invalid\n[]\n{"command":"invalid"}\n{"command":"local"}\n')
    runtime.read_commands(supervisor.commands, stream)
    with pytest.raises(runtime.Switch, match="local"):
        supervisor.spawn(["never-executed"])
    with pytest.raises(runtime.Switch, match="quit"):
        supervisor.check()


def test_owned_child_cannot_spoof_dashboard_binding(supervisor, monkeypatch):
    output = io.BytesIO(b"private information\nVelveteen dashboard: http://127.0.0.1:13131\n")
    child = SimpleNamespace(pid=1234, poll=lambda: 1, stdout=output)

    def launch(args, **options):
        assert options["start_new_session"] and options["cwd"] == supervisor.data
        assert options["stderr"] == subprocess.DEVNULL
        return child

    monkeypatch.setattr(subprocess, "Popen", launch)
    monkeypatch.setattr(runtime, "api", lambda *_: pytest.fail("unverified local server was contacted"))
    with pytest.raises(RuntimeError, match="child exited"):
        supervisor.start("local")
    assert not supervisor.children


def test_online_window_can_only_start_the_shared_model(supervisor, monkeypatch, capsys):
    modes = []
    def start(mode):
        modes.append(mode)
        supervisor.commands.put(("local", "share", "quit")[len(modes) - 1])
        return "http://127.0.0.1:12457/"
    monkeypatch.setattr(supervisor, "start", start)
    supervisor.run(online=True)
    assert modes == ["parallel"] * 3
    assert all(json.loads(row)["mode"] == "parallel" for row in capsys.readouterr().out.splitlines())


@pytest.mark.parametrize("endpoint", ["https://example.com/", "http://localhost:9090/",
                                      "http://127.0.0.1:80/", "http://127.0.0.1:65536/",
                                      "http://127.0.0.1:5555/?go=1", "http://127.0.0.1:5555/"])
def test_window_trial_refuses_remote_urls_and_existing_data(tmp_path, monkeypatch, endpoint):
    data = tmp_path / "workspace"
    if endpoint == "http://127.0.0.1:5555/":
        data.mkdir(mode=0o700)
    monkeypatch.setattr(runtime.sys, "argv", ["runtime.py", "--data-dir", str(data),
                                              "--online", "--smoke-network", endpoint])
    with pytest.raises(SystemExit) as exc:
        runtime.main()
    assert exc.value.code == 2 and not (data / "runtime.lock").exists()


def test_service_failure_redacts_logs_and_requires_manual_retry(supervisor, monkeypatch, capsys):
    modes = []

    def start(mode):
        modes.append(mode)
        if mode == "share":
            supervisor.commands.put("local")
            raise RuntimeError("private secret")
        supervisor.commands.put("share" if len(modes) == 1 else "quit")
        return "http://127.0.0.1:12457/"

    monkeypatch.setattr(supervisor, "start", start)
    supervisor.run()
    output = capsys.readouterr().out
    assert "private secret" not in output and str(supervisor.data) not in output
    assert [json.loads(row)["state"] for row in output.splitlines()] == [
        "starting", "ready", "starting", "error", "starting", "ready"]
    assert modes == ["local", "share", "local"]


def test_cancelled_first_install_preserves_files_and_allows_retry(supervisor, monkeypatch):
    def interrupted(*args, **kwargs):
        raise runtime.Switch("local")

    monkeypatch.setattr(supervisor, "spawn", interrupted)
    with pytest.raises(runtime.Switch, match="local"):
        supervisor.start_network()
    protected, = supervisor.data.glob("unfinished-*/passphrase")
    assert protected.stat().st_mode & 0o077 == 0
    calls = fake_sandbox(supervisor, monkeypatch)
    supervisor.start_network()
    assert "generate" in calls[0][0]
    assert protected.read_bytes() != (supervisor.network / "passphrase").read_bytes()


def test_immediate_reconnect_distinguishes_time_wait_from_live_listener():
    import socket

    try:
        listener = socket.socket()
    except PermissionError:
        pytest.skip("loopback sockets are unavailable")
    with listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((runtime.HOST, 0))
        port = listener.getsockname()[1]
        listener.listen()
        with pytest.raises(OSError):
            runtime.available_port(port)
        with socket.create_connection((runtime.HOST, port), timeout=1) as client:
            accepted, _ = listener.accept()
            accepted.close()
            assert client.recv(1) == b""
    assert runtime.available_port(port) == port


def test_sigterm_with_open_electron_pipe_ends_without_crash(tmp_path):
    import sys

    home = tmp_path / "Private profile"
    # Missing key with existing state halts before any service or network use.
    (home / "evolution").mkdir(parents=True)
    home.chmod(0o700)
    with subprocess.Popen([sys.executable, "-B", runtime.__file__, "--data-dir", str(home)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        try:
            assert json.loads(child.stdout.readline())["state"] == "starting"
            child.terminate()
            assert child.wait(timeout=10) == 0
            assert b"Fatal Python error" not in child.stderr.read()
        finally:
            if child.poll() is None:
                child.kill()


def test_parallel_mode_reuses_only_its_own_sandbox_and_preserves_existing_models(supervisor, monkeypatch):
    calls = fake_sandbox(supervisor, monkeypatch)
    original = supervisor.data
    # Prepare a saved sharing installation. Every process in this test is simulated.
    supervisor.prepare_identity()
    supervisor.start_network()
    supervisor.evolution.mkdir()
    (supervisor.evolution / "active.json").write_text("protected")
    saved = {path: path.read_bytes() for path in original.rglob("*") if path.is_file()}
    assert not (original / "parallel").exists()
    calls.clear()
    local = {"status": "ready", "training_available": True, "pilot": {"status": "evolving"}}
    parallel = {"status": "ready", "parallel": True}
    responses = iter([local, parallel, local, parallel, local])
    monkeypatch.setattr(runtime, "api", lambda port, route: next(responses))
    assert supervisor.start("parallel") == "http://127.0.0.1:12457/"
    root = original / "parallel"
    assert supervisor.data == root and root.stat().st_mode & 0o077 == 0
    assert (root / ".hc").read_text().splitlines() == [str(root / "holochain/local")]
    assert (root / "identity.ed25519").read_bytes() != saved[original / "identity.ed25519"]
    assert (root / "holochain/passphrase").read_bytes() != saved[original / "holochain/passphrase"]
    generate, conductor, issue, dashboard = (args for args, _ in calls)
    assert generate[generate.index("--network-seed") + 1] == "velveteen-network-model-parallel-v1"
    assert generate[generate.index("--app-id") + 1] == issue[issue.index("--app-id") + 1] == runtime.APP
    assert runtime.PAYLOAD / "holochain/happ/velveteen_sync.happ" in generate
    assert generate[generate.index("--root") + 1] == root / "holochain"
    assert conductor[-1] == root / "holochain/local/conductor-config.yaml"
    assert issue[issue.index("--output") + 1] == root / "holochain/app.token" and "--replace" in issue
    assert dashboard == [
        *supervisor.cli, "parallel", "desktop", "--root", root, "--identity", root / "identity.ed25519",
        "--from-run", runtime.PAYLOAD / "seed-run", "--evaluation", runtime.PAYLOAD / "datasets/evaluation",
        "--port", "12457", "--admin-url", "ws://127.0.0.1:12458", "--app-url", "ws://127.0.0.1:12457",
        "--app-token-file", root / "holochain/app.token", "--confirm-network", "--allow-training",
    ]
    assert re.fullmatch(calls[-1][1]["marker"], b"Velveteen dashboard: http://127.0.0.1:12457")
    (root / "model-history").write_text("preserved")
    isolated = {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}
    supervisor.close()
    supervisor.start("local")
    assert supervisor.data == original and supervisor.identity == original / "identity.ed25519"
    assert "--app-token-file" not in calls[-1][0]
    supervisor.close()
    supervisor.start("parallel")
    assert calls[-1][0] == dashboard
    assert sum("generate" in args for args, _ in calls) == 1
    assert not any("peer" in args and "run" in args for args, _ in calls)
    supervisor.close()
    supervisor.start("share")
    assert supervisor.data == original and "--experts" in calls[-1][0]
    assert all(path.read_bytes() == data for path, data in {**saved, **isolated}.items())


def test_parallel_smoke_seed_and_urls_stay_in_private_network(supervisor, monkeypatch):
    calls = fake_sandbox(supervisor, monkeypatch)
    url = "http://127.0.0.1:12345/"
    monkeypatch.setattr(runtime, "NETWORK", ("desktop-test-only", url, url))
    monkeypatch.setattr(runtime, "api", lambda port, route: {"status": "ready", "parallel": True})
    runtime.read_commands(supervisor.commands, io.BytesIO(b'{"command":"parallel"}\n{"command":"quit"}\n'))
    mode = supervisor.commands.get_nowait()
    assert mode == "parallel" and supervisor.commands.get_nowait() == "quit"
    supervisor.start(mode)
    args = calls[0][0]
    assert args[args.index("--network-seed") + 1] == "parallel-desktop-test-only"
    assert args[-5:] == ["network", "--bootstrap", url, "quic", url]
    assert not (supervisor.workspace / "identity.ed25519").exists()


@pytest.mark.parametrize("damage", ["sync bundle", "symlink", "public", "lost identity"])
def test_parallel_setup_fails_closed_before_starting_any_process(supervisor, monkeypatch, damage):
    calls = fake_sandbox(supervisor, monkeypatch)
    root = supervisor.data / "parallel"
    if damage == "sync bundle":
        (runtime.PAYLOAD / "holochain/happ/velveteen_sync.happ").write_bytes(b"corrupt")
    elif damage == "symlink":
        root.symlink_to(supervisor.data, target_is_directory=True)
    else:
        root.mkdir(mode=0o700)
        if damage == "public":
            root.chmod(0o755)
        else:
            (root / "shards").mkdir()
    with pytest.raises(ValueError):
        supervisor.start("parallel")
    assert not calls and not (supervisor.workspace / "identity.ed25519").exists()
    if damage == "lost identity":
        assert not (root / "identity.ed25519").exists()
