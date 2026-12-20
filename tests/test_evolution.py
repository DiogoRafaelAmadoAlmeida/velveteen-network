"""Private, synthetic training with no enrollment, charter or external data."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
from pathlib import Path
from threading import Event, Thread
import time
from types import SimpleNamespace

import pytest
import torch

from test_pilot_chat import chat
from test_server_streaming import _request
from velveteen import evolution, evolution_exchange, pacing, peer_transport
from velveteen.checkpoint import load_checkpoint, resolve_checkpoint
from velveteen.config import ModelConfig
from velveteen.evolution import Evolution, address
from velveteen.identity import create_identity
from velveteen.model import VelveteenLM
from velveteen.server import ContributionService, LocalHTTPServer


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "ci"))
    from run_pilot_chat import fixture
    seed, _ = fixture(tmp_path)
    for name in ("left", "right", "third"):
        create_identity(tmp_path / name / "key")

    def head(name="left"):
        return Evolution(tmp_path / name / "line", seed, tmp_path / name / "key",
                         tmp_path / "train", [tmp_path / "holdout"])

    return SimpleNamespace(seed=seed, head=head, root=tmp_path, cancel=Event())


def test_one_computer_continues_optimizer_and_signed_lineage_across_restart(lab):
    first = lab.head()
    seed = first.read()["active"]
    one = first.train(5, 1, lab.cancel)
    second = lab.head()
    assert second.read()["active"] == one
    two = second.train(5, 1, lab.cancel)
    assert two["generation"] == 2 and two["parent_model_id"] == one["model_id"]
    assert len({v["weight_hash"] for v in (seed, one, two)}) == 3
    model = VelveteenLM(ModelConfig.from_dict(two["architecture"]))
    optimizer = torch.optim.AdamW(model.parameters())
    meta = load_checkpoint(two["run"], model, optimizer, torch.Generator())
    assert meta["step"] == 10 and meta["parent_checkpoint_ids"] == [one["checkpoint_id"]]
    assert all(int(s["step"]) == 10 for s in optimizer.state.values())
    assert meta["metrics"]["tokens_processed_total"] == 640
    assert first.read()["active"] == two
    assert second.rollback() == one
    restored = lab.head()
    assert restored.read()["pilot_status"] == "rolled_back"
    assert restored.train(3, 1, lab.cancel)["parent_model_id"] == one["model_id"]
    assert len(restored.read()["history"]) == 4 and Path(two["run"]).is_dir()


def test_no_advance_for_regression_replay_or_stop(lab, monkeypatch):
    head = lab.head()
    seed = head.read()["active"]
    assert not evolution._improves([3, 4], [2, 4.001])
    assert not evolution._improves([3], [float("nan")])
    assert not evolution._improves([3], [3])
    with monkeypatch.context() as m:
        m.setattr(evolution, "_scores", lambda *a: [5.0])
        assert head.train(2, 1, lab.cancel) is None
    assert head.read()["active"] == seed
    lab.cancel.set()
    with pytest.raises(InterruptedError):
        head.train(2, 1, lab.cancel)
    assert head.read()["history"] == []
    with pytest.raises(ValueError):
        Evolution(head.root, lab.seed, head.identity, head.dataset, [head.dataset])


@pytest.mark.parametrize("damage", ["signature", "truncation", "weights", "key", "anchor"])
def test_corrupt_or_unexpected_state_never_becomes_chat(lab, damage):
    head = lab.head()
    empty = head.path.read_bytes()
    active = head.train(5, 1, lab.cancel)
    if damage == "signature":
        raw = json.loads(head.path.read_text())
        raw["history"][0]["body"]["after"] = [0.0]
        head.path.write_text(json.dumps(raw))
    elif damage == "truncation":
        head.path.write_bytes(empty)
    elif damage == "weights":
        (resolve_checkpoint(active["run"]) / "model.safetensors").write_bytes(b"changed")
    elif damage == "anchor":
        head.anchor.unlink()
    else:
        head.identity.write_bytes((lab.root / "right" / "key").read_bytes())
    with pytest.raises((OSError, ValueError)):
        lab.head()


def test_only_bound_fresh_holochain_models_can_help_an_independent_branch(lab, monkeypatch):
    left, right = lab.head(), lab.head("right")
    first = right.train(3, 1, lab.cancel)
    later = left.train(20, 1, lab.cancel)
    # Script the local conductor and transfer. Native delivery has a separate drill.
    shared = lab.root / "right" / "shared"
    profiles = []
    records = []
    client = SimpleNamespace(list_peer_profiles=lambda: profiles, list_contributions=lambda parent: records)
    profile = peer_transport._peer_profile(identity_path=left.identity, holochain_agent_pubkey="sender")
    profiles.append(dict(author="sender", profile=profile, holochain_agent_pubkey="sender"))

    def delivered(**kwargs):
        assert kwargs["network_parent_id"] == address(left.seed) != left.seed["model_id"]
        m = peer_transport.PeerBundleStore(shared).register(kwargs["bundle_dir"])
        dht = SimpleNamespace(list_datasets=lambda _: [], publish_dataset=lambda _: {"action_hash": "dataset"})
        entry, _ = peer_transport._contribution_record(dht, m)
        records.append(dict(holochain_agent_pubkey="wrong", contribution=entry))

    monkeypatch.setattr(peer_transport, "publish_contribution_bundle", delivered)
    evolution_exchange.publish(left, later, lab.root / "left" / "shared", client, lab.cancel)
    exchange = evolution_exchange.Exchange(right, shared)
    assert exchange.receive(client, lab.cancel) is None
    records[0]["holochain_agent_pubkey"] = "sender"
    good = exchange.receive(client, lab.cancel)
    assert good and good["generation"] == 2 and good["parent_model_id"] == first["model_id"]
    assert good["weight_hash"] not in (first["weight_hash"], later["weight_hash"])
    assert evolution_exchange.Exchange(lab.head("right"), shared).receive(client, lab.cancel) is None
    resumed = right.train(5, 1, lab.cancel)
    assert resumed["parent_model_id"] == good["model_id"]
    # A third identity can arrive after this branch has already merged and trained.
    third = lab.head("third")
    latest = third.train(50, 1, lab.cancel)
    profile = peer_transport._peer_profile(identity_path=third.identity, holochain_agent_pubkey="another")
    profiles.append(dict(author="another", profile=profile, holochain_agent_pubkey="another"))
    evolution_exchange.publish(third, latest, lab.root / "third" / "shared", client, lab.cancel)
    records[-1]["holochain_agent_pubkey"] = "another"
    joined = exchange.receive(client, lab.cancel)
    assert joined and joined["parent_model_id"] == resumed["model_id"]
    assert set(right.read()["consumed"]) == {left.agent, third.agent}
    assert right.rollback() == resumed
    assert evolution_exchange.Exchange(lab.head("right"), shared).receive(client, lab.cancel) is None


@contextmanager
def local_service(head):
    service = ContributionService(base_run=head.seed_run, dataset_dir=head.dataset, identity_path=head.identity,
                    admin_url=None, app_url=None, token_file=None, role_name="velveteen",
                    output_dir=head.root / "out", shared_dir=head.root / "shared", agent_name="local",
                    steps=5, num_threads=1, model_registry=head)
    try:
        server = LocalHTTPServer(0, None, head.root / "status.json", service, head)
    except PermissionError:
        pytest.skip("loopback listeners unavailable")
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .025}, daemon=True)
    thread.start()
    try:
        yield server, service
    finally:
        service._cancel_training.set()
        server.shutdown()
        server.server_close()
        thread.join(3)


def pause_second_round(head, monkeypatch):
    """Keep the first completed selection stable while the test uses the real Stop API."""
    ready = Event()
    train = head.train
    first = True

    def controlled(steps, threads, cancel, **kwargs):
        nonlocal first
        if first:
            first = False
            return train(steps, threads, cancel, **kwargs)
        ready.set()
        assert cancel.wait(10)
        raise InterruptedError

    monkeypatch.setattr(head, "train", controlled)
    return ready


def test_local_dashboard_consent_stop_and_next_message(lab, monkeypatch):
    head = lab.head()
    ready = pause_second_round(head, monkeypatch)
    pacer = pacing.AdaptivePacer(sample=pacing.ResourceSample)
    monkeypatch.setattr(pacing, "AdaptivePacer", lambda: pacer)
    with local_service(head) as (server, service):
        assert service.status()["sharing"] is False
        assert _request(server.server_port, "/api/training", {"confirm_share": True})[0] == 400
        assert head.read()["history"] == []
        seed = server.runtime
        status, _, raw = _request(server.server_port, "/api/training", {"confirm_train": True})
        assert status == 202
        job_id = json.loads(raw)["id"]
        assert ready.wait(30), service.status()
        assert service.status()["job"]["phase"] == "training"
        assert _request(server.server_port, "/api/training/stop", {"job_id": job_id})[0] == 202
        deadline = time.monotonic() + 5
        while service.status()["job"]["status"] != "cancelled":
            assert time.monotonic() < deadline
            time.sleep(.025)
        active = head.read()["active"]
        assert server.runtime is not seed and active["generation"] == 1
        assert chat(server, active) == chat(server, active, stream=True)
    with local_service(lab.head()) as (server, service):
        assert service.status()["job"]["status"] == "idle"
        assert server.runtime.metadata["checkpoint_id"] == active["checkpoint_id"]


def test_stream_keeps_starting_weights_and_corruption_keeps_last_good_model(lab, monkeypatch):
    head = lab.head()
    with local_service(head) as (server, service):
        seed = head.read()["active"]
        entered, release = Event(), Event()
        generate = server.runtime.model.generate_tokens
        def paused(*args, **kwargs):
            entered.set()
            assert release.wait(30)
            yield from generate(*args, **kwargs)
        monkeypatch.setattr(server.runtime.model, "generate_tokens", paused)
        with ThreadPoolExecutor(max_workers=1) as pool:
            in_flight = pool.submit(chat, server, seed, stream=True)
            try:
                assert entered.wait(10)
                active = head.train(5, 1, lab.cancel)
                chat(server, active)
            finally:
                release.set()
            in_flight.result()
        (resolve_checkpoint(active["run"]) / "model.safetensors").write_bytes(b"wrong")
        assert server.pilot_snapshot()[1]["status"] == "blocked"
        chat(server, active)


def test_offline_cli_reopens_existing_branch_without_training(lab, monkeypatch):
    from velveteen.cli import main
    from run_pilot_chat import port
    head = lab.head()
    active = head.train(5, 1, lab.cancel)
    observed = []
    def inspect(server):
        assert server.contribution_service.status()["job"]["status"] == "idle"
        assert not server.contribution_service.status()["sharing"]
        observed.append(server.pilot_snapshot()[1]["checkpoint_id"])
    monkeypatch.setattr(LocalHTTPServer, "serve_forever", inspect)
    try:
        args = ["serve", "--port", str(port()), "--run", str(lab.seed),
                "--network-status-file", str(lab.root / "private.json"),
                "--contribute-dataset", str(head.dataset), "--identity", str(head.identity),
                "--evolution-dir", str(head.root), "--evaluation-dataset", str(head.evaluation[0])]
        main(args)
        main([*args, "--rollback-evolution"])
    except PermissionError:
        pytest.skip("loopback listeners unavailable")
    assert observed == [active["checkpoint_id"], head.seed["checkpoint_id"]]


def test_slow_peer_does_not_gate_start_and_a_busy_port_does_not_roll_back(lab, monkeypatch):
    from velveteen.cli import main
    head = lab.head()
    current = head.train(5, 1, lab.cancel)
    with local_service(head) as (server, service):
        service.token_file = lab.root / "token"
        release = Event()
        monkeypatch.setattr(service, "peer_status", lambda **kw: release.wait(5))
        try:
            status = service.status()
            assert status["peer"] == {"status": "checking"} and status["enabled"] and status["sharing"]
            with pytest.raises(OSError):
                main(["serve", "--port", str(server.server_port), "--run", str(lab.seed),
                      "--network-status-file", str(lab.root / "private.json"),
                      "--contribute-dataset", str(head.dataset), "--identity", str(head.identity),
                      "--evolution-dir", str(head.root), "--evaluation-dataset", str(head.evaluation[0]),
                      "--rollback-evolution"])
            assert head.read()["active"] == current
        finally:
            release.set()


def test_offline_publication_failure_does_not_block_incoming_or_local_training(lab, monkeypatch):
    head = lab.head()
    pacer = pacing.AdaptivePacer(sample=pacing.ResourceSample)
    with local_service(head) as (_, service):
        service.token_file = lab.root / "unavailable"
        monkeypatch.setattr(service, "_client", lambda **kw: SimpleNamespace(close=lambda: None))
        monkeypatch.setattr(pacing, "AdaptivePacer", lambda: pacer)
        def fail(*args):
            raise ValueError("outbound limit")
        def receive(self, client, cancel):
            assert head.read()["active"]["generation"] == 1
            cancel.set()
        monkeypatch.setattr(evolution_exchange, "publish", fail)
        monkeypatch.setattr(evolution_exchange.Exchange, "receive", receive)
        service._job = dict(id="test", status="queued")
        service._run("test", lab.cancel)
        assert lab.cancel.is_set() and service._job["status"] == "cancelled"


def test_network_generation_requires_fresh_matching_sharing_status_and_keeps_chat_local(lab):
    from urllib.request import urlopen
    head = lab.head()
    with local_service(head) as (server, service):
        now = int(time.time())
        live = dict(schema_version=1, connected_nodes=2, checkpoint_id=head.seed["checkpoint_id"],
                    updated_at_unix_seconds=now, valid_until_unix_seconds=now + 120, network_generation=17)

        def health(**changes):
            server.network_status_file.write_text(json.dumps(dict(live, **changes)))
            with urlopen(f"http://127.0.0.1:{server.server_port}/api/health", timeout=5) as reply:
                info = json.load(reply)
            assert info["generation"] == info["pilot"]["generation"] == 0
            return info["network"]

        assert "network_generation" not in health()
        service.token_file = lab.root / "token"
        assert health()["network_generation"] == 17
        assert health(connected_nodes=1, network_generation=0)["network_generation"] == 0
        for changes in (dict(checkpoint_id=None), dict(checkpoint_id="sha256:" + "a" * 64),
                        dict(valid_until_unix_seconds=now), dict(updated_at_unix_seconds=now + 60),
                        *(dict(network_generation=x) for x in (None, -1, True, 2.5, 2**53, "8"))):
            assert "network_generation" not in health(**changes)
        service.token_file = None
        assert "network_generation" not in health()
        assert service.status()["job"]["status"] == "idle" and not head.read()["history"]
