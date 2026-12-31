"""CLI lifecycle checks with local temporary models and no real conductor or server."""
import json
import signal
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_parallel_wire import Client, Network
from velveteen import cli, parallel_cli, parallel_pool, server
from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import prepare_dataset
from velveteen.identity import create_identity
from velveteen.model import VelveteenLM
from velveteen.parallel_worker import MIB
from velveteen.tokenizer import ByteBPETokenizer

CONNECTION = ["--admin-url", "ws://127.0.0.1:28888", "--app-url", "ws://127.0.0.1:28889",
              "--app-token-file", "local-test.token", "--confirm-network"]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # Even an accidental opt-in cannot contact an installed conductor.
        client = Client(tmp_path / "key", Network())
        client.close = Mock()

        def publish(profile):
            client.net.records.append({"holochain_agent_pubkey": client.key, "profile": profile})
            return {"action_hash": "local-test"}

        client.publish_peer_profile = Mock(side_effect=publish)
        bridge = Mock(return_value=client)
        monkeypatch.setattr(parallel_cli, "HolochainClient", bridge)
        root, seed = tmp_path / "session", tmp_path / "seed"
        tok = ByteBPETokenizer.train(["a small test"], vocab_size=260)
        tok.save(seed / "tokenizer.json")
        common = ["--root", str(root), "--identity", str(client.path)]
        init = ["--tokenizer", str(seed / "tokenizer.json"), "--width", "16", "--layers", "2",
                "--heads", "2", "--context", "8"]
        yield SimpleNamespace(key=client.path, root=root, seed=seed, tok=tok, bridge=bridge, client=client,
                              common=common, run=["parallel", "run", *common], init=init)
    finally:
        torch.set_num_threads(previous)


def _checkpoint(lab):
    model = VelveteenLM(ModelConfig(vocab_size=lab.tok.vocab_size, d_model=16, n_heads=2,
                                   n_layers=1, context_length=12))
    return save_checkpoint(lab.seed, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 1,
                           model.config, {}, lab.tok.tokenizer_id, "fixture", "digest", {})


def test_offline_initialization_restore_chat_growth_and_rollback(lab, capsys):
    def invoke(*args):
        assert cli.main([*lab.run, *args, "--prompt", "abc", "--max-new-tokens", "2"]) == 0
        return json.loads(capsys.readouterr().out)

    first = invoke(*lab.init, "--memory-mib", "1")
    assert lab.root.stat().st_mode & 0o077 == 0
    assert first["layers"] == 2 and first["generation"] == 0 and isinstance(first["text"], str)
    lab.seed.rename(lab.seed.with_name("withheld"))
    assert invoke("--progressive")["model_id"] == first["model_id"]
    larger = invoke("--grow", "2")
    assert larger["layers"] == 4 and larger["text"] == first["text"]
    assert invoke("--rollback")["model_id"] == first["model_id"]
    lab.bridge.assert_not_called()


def test_disk_allowance_is_independent_of_cli_ram_after_reopen(lab):
    settings = lab.root / "storage-limit.json"
    assert cli.main([*lab.run, *lab.init, "--memory-mib", "256"]) == 0
    assert json.loads(settings.read_text()) == {"disk_bytes": 1024 * MIB}
    assert cli.main([*lab.run, "--storage-gib", "517"]) == 0
    assert cli.main([*lab.run, "--memory-mib", "128"]) == 0
    assert json.loads(settings.read_text()) == {"disk_bytes": 517 * 1024 * MIB}


def test_disk_override_below_retained_history_leaves_saved_limit_intact(lab):
    assert cli.main([*lab.run, *lab.init, "--storage-gib", "4"]) == 0
    settings = lab.root / "storage-limit.json"
    saved = settings.read_bytes()
    extra = lab.root / "shards" / "legacy"
    extra.mkdir()
    with (extra / "retained.safetensors").open("wb") as stream:
        stream.truncate(1024 * MIB)
    with pytest.raises(SystemExit):
        cli.main([*lab.run, "--storage-gib", "1"])
    assert settings.read_bytes() == saved


def test_import_and_train_with_full_public_consent(lab, tmp_path, capsys):
    checkpoint = _checkpoint(lab)
    for name in ("source", "test"):
        raw = tmp_path / (name + ".txt")
        raw.write_text(f"First paragraph of the {name} example.\n\nSecond paragraph of our {name} example.\n")
        prepare_dataset(raw, tmp_path / name, name, "CC0-1.0")
    assert cli.main([*lab.run, "--from-run", str(lab.seed), "--steps", "1", "--allow-training",
                     "--confirm-public-data", "--dataset", str(tmp_path / "source"),
                     "--evaluation", str(tmp_path / "test")]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    result, summary = events[-2:]
    assert result["status"] == "completed" and result["completed"] == 1
    assert summary["source"]["checkpoint"] == checkpoint
    assert result["after"] > 0 and result["before"] > 0
    assert (lab.root / "head.json").is_file()
    lab.bridge.assert_not_called()


def test_mixed_curriculum_is_explicit_and_keeps_public_data_consent(lab, tmp_path, capsys):
    raw = tmp_path / "eval.txt"
    raw.write_text("A small boat rocks on the river.\n\nA child watches the sparrows in the garden.")
    prepare_dataset(raw, tmp_path / "exam", "separate test fixture", "CC0-1.0")
    args = [*lab.run, *lab.init, "--steps", "1", "--allow-training", "--mixed-curriculum",
            "--evaluation", str(tmp_path / "exam")]
    for incomplete in (["--discover-books"], ["--confirm-public-data", "--dataset", str(tmp_path / "exam")]):
        with pytest.raises(SystemExit):
            cli.main([*args, *incomplete])
    assert not lab.root.exists()
    assert cli.main([*args, "--confirm-public-data", "--discover-books"]) == 0
    result = json.loads(capsys.readouterr().out.splitlines()[-2])
    assert result["study"]["subject"] == "mathematics" and result["study"]["attempts"] == 1
    assert (lab.root / "study-baseline.json").is_file()
    lab.bridge.assert_not_called()


@pytest.mark.parametrize("extra", [
    ["--admin-url", "ws://127.0.0.1:32001"], CONNECTION[:-1], ["--confirm-network"],
    ["--admin-url", "ws://example.invalid:8000", *CONNECTION[2:]],
    [*CONNECTION, "--prompt", "not confirmed"],
    [*CONNECTION[:-1], "--confirm-net"],
    ["--steps", "3", "--dataset", "train", "--evaluation", "test"],
    ["--steps", "2", "--confirm-public-data", "--dataset", "train", "--evaluation", "test"],
    ["--steps", "2", "--allow-training", "--discover-books", "--evaluation", "test"],
    ["--steps", "1", "--allow-training", "--confirm-public-data", "--dataset", "train"],
    ["--discover-books"], ["--memory-mib", "0"], ["--grow", "0"], ["--copies", "33"],
    ["--storage-gib", "0"], ["--storage-gib", "-1"], ["--storage-gib", "1048577"],
])
def test_bad_flags_are_rejected_before_publication_or_mutation(lab, extra):
    with pytest.raises(SystemExit) as error:
        cli.main([*lab.run, *lab.init, *extra])
    assert error.value.code == 2
    assert not lab.root.exists()
    lab.bridge.assert_not_called()


def test_desktop_runtime_flags_registration_and_background_refresh(lab, monkeypatch):
    _checkpoint(lab)
    raw = lab.root.parent / "public.txt"
    raw.write_text("A first example for the test.\n\nA second example for the test.\n")
    holdout = lab.root.parent / "holdout"
    prepare_dataset(raw, holdout, "Synthetic test", "CC0-1.0")
    lab.client.net.records.clear()
    ready = threading.Event()
    real_refresh = parallel_pool.Pool.refresh
    pools = []

    def observe(pool, profiles):
        assert threading.current_thread() is not threading.main_thread()
        real_refresh(pool, profiles)
        ready.set()

    def loopback(pool, port):
        pools.append(pool)
        assert ready.wait(5)
        assert port == 32000 and pool.worker.training and pool.worker.budget == 64*MIB
        assert pool.worker.disk_budget == 16 * 1024 * MIB
        assert pool.pipe.copies == 0 and pool.status()["peers"] == 1
        assert pool.status()["job"]["status"] == "idle"
        assert pool.status()["model"]["generation"] == 0
        assert pool.worker.root == lab.root / "shared-v2" / "shards"

    monkeypatch.setattr(parallel_pool.Pool, "refresh", observe)
    monkeypatch.setattr(server, "serve_parallel", loopback)
    args = ["parallel", "desktop", *lab.common, "--from-run", str(lab.seed), "--evaluation", str(holdout),
            "--port", "32000", *CONNECTION, "--allow-training", "--storage-gib", "16"]
    assert cli.main(args) == 0
    assert pools[0].stop.is_set() and pools[0].wire._stop.is_set()
    assert lab.bridge.call_args.kwargs["checkpoint_sync"] is True
    assert lab.client.publish_peer_profile.call_count == 1
    assert lab.client.close.call_count == 1
    # Restart with exactly the same identity and source, without republishing.
    ready.clear()

    def restart(pool, port):
        assert ready.wait(5)
        assert pool.status()["synced"] and "role" not in pool.status()
        assert pool.status()["model"]["model_id"] == pools[0].status()["model"]["model_id"]
        raise RuntimeError("test shutdown")

    monkeypatch.setattr(server, "serve_parallel", restart)
    with pytest.raises(SystemExit) as failure:
        cli.main(args)
    assert failure.value.code == 1
    assert lab.client.publish_peer_profile.call_count == 1
    assert lab.client.close.call_count == 2


def test_worker_requires_named_owners_and_releases_listener(lab, tmp_path, monkeypatch):
    base = ["parallel", "worker", *lab.common, *CONNECTION]
    for extra in ([], ["--owner", "unknown"]):
        with pytest.raises(SystemExit):
            cli.main([*base, *extra])
    lab.bridge.assert_not_called()
    allowed = create_identity(tmp_path / "owner")["agent_id"]
    observed = []
    real_connect = parallel_cli._connect

    def stop_after_start(args, agent, worker, stop, stack):
        wire = real_connect(args, agent, worker, stop, stack)
        assert worker.allowed == {allowed} and not worker.training
        assert not worker.handle(allowed, "capacity", {})[0]["training"]
        with pytest.raises(ValueError, match="allowed"):
            worker.handle(agent, "capacity", {})
        observed.append(wire)
        stop.set()
        return wire

    monkeypatch.setattr(parallel_cli, "_connect", stop_after_start)
    before = signal.getsignal(signal.SIGTERM)
    assert cli.main([*base, "--owner", allowed]) == 0
    assert before == signal.getsignal(signal.SIGTERM)
    assert observed[0]._stop.is_set()
    lab.client.close.assert_called_once()


def test_refresh_retries_renews_a_near_expiry_profile_and_clears_error(lab):
    from velveteen.parallel_wire import Wire

    wire = Wire(lab.client, lab.key, Mock())
    near = {wire.agent_id: {"expires_at_unix_seconds": int(time.time()) + 15}}
    original = wire.refresh()
    wire.refresh = Mock(side_effect=[RuntimeError("offline"), near, original])
    pool = SimpleNamespace(network_error="", refresh=Mock())
    observed = []

    def wait(seconds):
        observed.append((seconds, pool.network_error))

    stop = SimpleNamespace(wait=wait, is_set=lambda: len(observed) >= 2)
    parallel_cli._heartbeat(wire, lab.key, stop, pool)
    assert observed[0][0] == 10 and observed[0][1] and observed[1] == (10, "")
    pool.refresh.assert_called_once_with(original)
    lab.client.publish_peer_profile.assert_called_once()


def test_connected_run_places_blocks_and_calls_a_named_worker(lab, tmp_path, capsys):
    from velveteen.parallel_wire import Wire
    from velveteen.parallel_worker import Worker

    remote = Client(tmp_path / "contributor", lab.client.net)
    worker = Worker(tmp_path / "other-store", MIB, allowed=[lab.client.agent_id])
    listener = Wire(remote, remote.path, worker.handle).start()
    try:
        assert cli.main([*lab.run, *lab.init, *CONNECTION, "--progressive", "--confirm-public-data",
                         "--prompt", "Public test prompt", "--max-new-tokens", "1"]) == 0
        summary = json.loads(capsys.readouterr().out)
        assert summary["layers"] == 3 and summary["growth_peak"] == 2
        assert set(summary["assigned_bytes"]) == {lab.client.agent_id, remote.agent_id}
        assert worker.current_bytes > 0
        requests = [json.loads(event["message"]["payload"]) for event in lab.client.net.sent]
        assert any(p["op"] == "forward" and p["recipient"] == remote.agent_id for p in requests)
        assert not any(p["op"] == "backward" for p in requests)
    finally:
        listener.close()
