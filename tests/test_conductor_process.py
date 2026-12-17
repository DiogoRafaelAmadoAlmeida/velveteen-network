"""A sandbox shutdown must not target a second checkout with the same layout."""
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace

import pytest

from scripts.ci import run_native_peer_exchange as native
from velveteen.conductor_process import conductor_config


def test_sandbox_cleanup_selects_only_its_own_config(tmp_path, monkeypatch):
    relative = Path("artifacts/peer-node/conductors/local/conductor-config.yaml")
    here, other = tmp_path.resolve() / "test checkout", tmp_path.resolve() / "other checkout"
    for root in (here, other):
        (root / relative).parent.mkdir(parents=True)
        (root / relative).touch()
    monkeypatch.chdir(here)
    # Model a process originally launched under the other checkout, a process
    # that has already exited, and a sandbox launched with an absolute path.
    resolve = Path.resolve

    def resolve_cwd(path, strict=False):
        if path == Path("/proc/101/cwd"):
            return other
        if path == Path("/proc/102/cwd"):
            raise PermissionError
        return resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve_cwd)
    sibling = here / relative.parent.parent / "other" / relative.name
    sibling.parent.mkdir()
    sibling.touch()
    rows = [
        f"101 holochain --piped --structured=Log --config-path {relative}",
        f"102 holochain --config-path {relative}",
        f"103 /opt/peer tools/holochain --piped --structured=Log --config-path {here / relative}",
        f"104 holochain --config-path {other / relative}",
        f"105 unrelated --config-path {here / relative}",
        f"106 holochain --piped --structured=Log --config-path {sibling}",
        f"107 holochain --unexpected --config-path {here / relative}",
        f"108 python /tmp/holochain --config-path {here / relative}",
    ]
    monkeypatch.setattr(native, "checked", lambda *_: SimpleNamespace(stdout="\n".join(rows)))
    assert native.sandbox_conductor_pids(here / "artifacts/peer-node") == [103]
    assert conductor_config("101", rows[0].split(" ", 1)[1]) == other / relative
    assert conductor_config("102", rows[1].split(" ", 1)[1]) is None
    command = native.sandbox_command(Path("artifacts/peer-node"), network_seed="isolated")
    assert Path(command[command.index("--root") + 1]) == here / relative.parent.parent
    monkeypatch.setattr(native, "sandbox_conductor_pids", lambda *a, **kw: pytest.fail("No sandbox was started"))
    native.stop_sandbox_conductor(None, here / "artifacts/peer-node")


def test_dashboard_disconnect_only_signals_the_saved_config(tmp_path, monkeypatch):
    from velveteen import server

    monkeypatch.chdir(tmp_path)
    home = Path("conductors/local")
    home.mkdir(parents=True)
    Path(".hc").write_text(f"{home}\n")
    config = home / "conductor-config.yaml"
    config.touch()
    # Never signal a process for which we cannot establish the cwd.
    prefix = f"{os.getuid()} holochain --piped --structured=Log --config-path"
    rows = [f"99999999 {prefix} {config}", f"102 {prefix} {config.resolve()}"]
    sent = []
    monkeypatch.setattr(server.subprocess, "check_output", lambda *a, **kw: "\n".join(rows))
    monkeypatch.setattr(server.os, "kill", lambda pid, sig: sent.append((pid, sig)))

    def offline(*args, **kwargs):
        raise ConnectionRefusedError

    monkeypatch.setattr(server.socket, "create_connection", offline)
    service = server.ContributionService(
        base_run=tmp_path, dataset_dir=None, identity_path=tmp_path / "agent",
        admin_url="ws://127.0.0.1:29900", app_url="ws://127.0.0.1:29901",
        token_file=tmp_path / "token", conductor_passphrase_file=tmp_path / "secret",
        role_name="velveteen", output_dir=tmp_path, shared_dir=tmp_path,
        agent_name="test", steps=1, num_threads=1,
    )
    monkeypatch.setattr(service, "status", lambda: service._peer_status)
    assert service.disconnect() == {"status": "disconnected"}
    assert sent == [(102, signal.SIGTERM)]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process working directory")
def test_relative_config_uses_actual_process_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "conductor-config.yaml"
    config.touch()
    cmd = "holochain --piped --structured=Log --config-path conductor-config.yaml"
    assert conductor_config(str(os.getpid()), cmd) == config.resolve()
