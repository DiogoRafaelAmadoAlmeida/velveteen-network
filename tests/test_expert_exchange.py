"""Private scripted hApp events. The independent native drill uses three real conductors."""
import base64
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from velveteen import evolution, expert_exchange as wire, experts, peer_transport as peer
from velveteen.dataset import canonical_json
from velveteen.expert_bank import _decoder
from velveteen.identity import create_identity


class Client:
    """Mock only the native bridge. Trainers, signatures, stores, events and verification are real."""

    def __init__(self, mesh, head, name):
        self.mesh, self.head, self.name = mesh, head, name
        self.shared = mesh.root / name / "shared"
        self.requests = []
        self.received = Event()
        mesh.clients[name] = self
        profile = peer._peer_profile(identity_path=head.identity, holochain_agent_pubkey=name)
        mesh.profiles.append(dict(holochain_agent_pubkey=name, profile=profile))
        self.inbox = wire.ReplicaInbox(head.seed, head.agent, head.seed_run, head.identity, self.shared, self)

    def local_agent_pubkey(self):
        return self.name

    def list_peer_profiles(self):
        return self.mesh.profiles

    def list_datasets(self, dataset):
        return []

    def publish_dataset(self, dataset):
        return {"action_hash": "dataset"}

    def publish_contribution(self, entry, action):
        assert action == "dataset" and len(entry["architecture_id"].encode()) <= 128
        assert not any(key in entry for key in ("weights", "tensors", "path", "text"))
        self.mesh.records.append(dict(contribution=entry, holochain_agent_pubkey=self.name))
        return {"action_hash": "offer"}

    def list_contributions(self, parent):
        return [r for r in self.mesh.records if r["contribution"]["parent_checkpoint_sha256"] == parent]

    def _deliver(self, target, event, **fields):
        if target not in self.mesh.clients:
            raise TimeoutError("peer offline")
        inbox = self.mesh.clients[target].inbox
        message = dict(event=event, from_agent=self.name, **fields)
        assert inbox.handles(message)
        inbox.handle_event(message)

    def request_contribution_transfer(self, target, cid):
        self.requests.append((target, cid))
        self._deliver(target, "request", contribution_id=cid)

    def push_contribution_transfer(self, *, remote_agent_pubkey, bundle_dir, contribution_id):
        assert bundle_dir.parent == self.shared / wire.CACHE
        for kind, field, name in (("manifest", "manifest_json", "manifest.json"),
                                  ("chunk", "bytes", "update.safetensors")):
            signal = dict(type=kind, total_chunks=1, contribution_id=contribution_id)
            signal[field] = base64.b64encode((bundle_dir / name).read_bytes()).decode()
            if kind == "chunk":
                signal["chunk_index"] = 0
            self._deliver(remote_agent_pubkey, "transfer", signal=signal)
        return {"contribution_id": contribution_id}

    def acknowledge_contribution_transfer(self, target, cid):
        self._deliver(target, "ack", contribution_id=cid)
        self.received.set()


@pytest.fixture(scope="module")
def donor(tmp_path_factory):
    root = tmp_path_factory.mktemp("expert-donor")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "ci"))
        from run_pilot_chat import fixture
        seed, _ = fixture(root)
    create_identity(root / "key")
    head = evolution.Evolution(root / "line", seed, root / "key", root / "train", [root / "holdout"])
    cancel = Event()
    active = head.train(5, 1, cancel)
    model, tokenizer = _decoder(active, Path(active["run"]))
    data = head.material()[0]
    tensors = experts.train_expert(model, tokenizer, data, 10, 7, cancel)
    evidence = dict(seed=7, steps=10, tokens=10 * experts.BATCH_SIZE * model.config.context_length,
                    metrics=experts.losses(model, tokenizer, data, tensors, cancel), provenance=evolution._provenance(data))
    return head, tensors, evidence


@pytest.fixture
def mesh(donor, tmp_path):
    head, tensors, evidence = donor
    net = SimpleNamespace(profiles=[], records=[], clients={}, root=tmp_path, cancel=Event(),
                          tensors=deepcopy(tensors), evidence=deepcopy(evidence))
    net.a = Client(net, head, "left")

    def recipient(name):
        root = tmp_path / name
        create_identity(root / "key")
        return Client(net, evolution.Evolution(root / "line", head.seed_run, root / "key",
                                               head.dataset, head.evaluation), name)

    net.b, net.c = recipient("right"), recipient("third")
    return net


def publish(net, source=None, tensors=None, evidence=None):
    source = source or net.a
    result = wire.publish(source.head, source.head.read()["active"], tensors or net.tensors,
                          source.shared, source, net.cancel, evidence=evidence or net.evidence)
    assert result["transport"] == "holochain-p2p"
    assert Path(result["shared_dir"]) == source.shared / wire.CACHE
    return result["contribution_id"]


def test_replica_survives_author_dropout_with_same_signature_and_no_new_authorship(mesh):
    a, b, c = mesh.a, mesh.b, mesh.c
    cid = publish(mesh)
    parent = wire.address(a.head.seed)
    assert parent != evolution.address(a.head.seed) and not a.list_contributions(evolution.address(a.head.seed))
    assert not peer.PeerBundleStore(a.shared).list()
    b.inbox.sync({a.head.agent})
    assert b.received.wait(5), b.inbox.errors
    first = wire.Exchange(b.head, b.shared).receive(b, mesh.cancel)
    manifest, tensors = first
    assert manifest["agent_id"] == a.head.agent and manifest["contribution_id"] == cid
    assert manifest["training_tokens"] == mesh.evidence["tokens"]
    assert manifest["metrics"] == mesh.evidence["metrics"]
    assert manifest["training_config"]["learning_rate"] == experts.LEARNING_RATE
    assert manifest["delta_bytes"] < wire.MAX_BYTES and manifest["parent_checkpoint_id"] == parent
    assert all(torch.equal(value, tensors[k]) for k, value in mesh.tensors.items())
    # Lose the sole publisher and restart the second peer's cache before C joins.
    mesh.clients.pop(a.name)
    b.inbox = wire.ReplicaInbox(b.head.seed, b.head.agent, b.head.seed_run, b.head.identity, b.shared, b)
    reachable = {a.head.agent}  # stale probes falsely mark A reachable and miss B entirely
    c.inbox.sync(reachable)
    assert c.requests == [(a.name, cid)] and not c.received.is_set()
    c.inbox._pending_requests[cid] -= 16
    c.inbox.sync(reachable)
    assert c.received.wait(5), c.inbox.errors
    assert c.requests == [(a.name, cid), (b.name, cid)]
    exchange = wire.Exchange(c.head, c.shared)
    second = exchange.receive(c, mesh.cancel)
    assert second[0] == manifest and all(torch.equal(tensors[k], second[1][k]) for k in tensors)
    assert exchange.receive(c, mesh.cancel) is None
    assert len(mesh.records) == 1 and c.head.read()["history"] == []


@pytest.mark.parametrize("damage", ["signer", "author", "tokenizer", "stale", "future", "version", "seed"])
def test_discovery_ignores_mismatches_before_fetch(mesh, damage):
    cid = publish(mesh)
    row = mesh.records[0]
    entry = row["contribution"]
    if damage == "signer":
        mesh.profiles[0]["profile"]["signing_proof"] = "0" * 128
    elif damage == "author":
        row["holochain_agent_pubkey"] = mesh.c.name
    elif damage == "tokenizer":
        entry["tokenizer_id"] = cid
    elif damage == "seed":
        entry["parent_checkpoint_sha256"] = cid
    elif damage == "version":
        entry["architecture_id"] = entry["architecture_id"].replace("expert-v1", "expert-v2")
    else:
        stamp = datetime.now(timezone.utc) + timedelta(days=2 if damage == "future" else -2)
        entry["architecture_id"] = wire._version(mesh.a.head.seed, stamp.isoformat(timespec="microseconds"))
    mesh.b.inbox.sync({mesh.a.head.agent})
    assert not mesh.b.requests


@pytest.mark.parametrize("damage", ["shape", "dtype", "norm", "nonfinite", "tokens", "provenance", "size"])
def test_no_publication_for_invalid_expert_or_false_training_evidence(mesh, damage, monkeypatch):
    weights = {k: v.clone() for k, v in mesh.tensors.items()}
    if damage == "shape":
        weights["down"] = weights["down"][:-1].contiguous()
    elif damage == "dtype":
        weights["up"] = weights["up"].double()
    elif damage == "norm":
        weights["up"].fill_(1000.0)
    elif damage == "nonfinite":
        weights["down"].fill_(float("nan"))
    elif damage == "tokens":
        mesh.evidence["tokens"] += 1
    elif damage == "provenance":
        mesh.evidence["provenance"]["dataset_id"] = mesh.a.head.agent
    else:
        monkeypatch.setattr(wire, "MAX_BYTES", 8)
    with pytest.raises(ValueError):
        publish(mesh, tensors=weights)
    assert not mesh.records and not mesh.a.inbox.store.list()


def test_expert_only_publication_requires_exact_signed_local_selection(mesh, monkeypatch):
    from velveteen.expert_bank import ExpertBank

    monkeypatch.setattr("velveteen.expert_bank.secrets.randbelow", lambda _: 7)
    sender = mesh.b
    sender.head.experts = ExpertBank(sender.head)
    assert sender.head.read()["history"] == []
    tensors, evidence = sender.head.experts.learn(None, 20, mesh.cancel)
    cid = publish(mesh, sender, tensors, evidence)
    manifest = peer._bundle_manifest(sender.inbox.store.get(cid), verify_delta=True)
    assert "sha256:" + manifest["delta_sha256"] == sender.head.experts.snapshot(sender.head.seed).members[0]["id"]
    tensors["up"][0, 0] += .001
    with pytest.raises(ValueError, match="signed local training"):
        publish(mesh, sender, tensors, evidence)
    assert len(mesh.records) == 1


def test_recheck_assembled_bytes_record_binding_and_freshness(mesh, monkeypatch):
    a, b = mesh.a, mesh.b
    cid = publish(mesh)
    path = a.inbox.store.get(cid)
    raw = (path / "manifest.json").read_bytes()
    data = (path / "update.safetensors").read_bytes()
    send = b.inbox.handle_event
    monkeypatch.setattr(b, "request_contribution_transfer", lambda *_: None)
    b.inbox.sync({a.head.agent})

    def push(source, kind, value):
        signal = dict(type=kind, total_chunks=1, contribution_id=cid, chunk_index=0)
        signal["manifest_json" if kind == "manifest" else "bytes"] = base64.b64encode(value).decode()
        send(dict(event="transfer", from_agent=source, signal=signal))

    push(mesh.c.name, "manifest", raw)
    assert not list(b.inbox.output.glob(".peer-transfer-*"))
    push(a.name, "manifest", raw)
    push(a.name, "chunk", data[:-1] + bytes([data[-1] ^ 1]))
    assert "hash" in b.inbox.errors[cid]
    assert not list(b.inbox.output.glob(".peer-transfer-*"))
    push(a.name, "manifest", canonical_json(dict(json.loads(raw), signature="0" * 128)))
    push(a.name, "chunk", data)
    assert "signature" in b.inbox.errors[cid]
    mesh.records[0]["contribution"]["training_tokens"] += 1
    push(a.name, "manifest", raw)
    push(a.name, "chunk", data)
    assert "Holochain record" in b.inbox.errors[cid]
    assert not b.received.is_set() and b.inbox.store.get(cid) is None
    with monkeypatch.context() as context:
        context.setattr(wire.time, "time", lambda: datetime.fromisoformat(json.loads(raw)["created_utc"]).timestamp()
                        + wire.MAX_AGE + 1)
        with pytest.raises(ValueError, match="stale"):
            wire._verify(path, a.head.seed, cid)


def test_bounded_rotation_reaches_late_index_entries_and_mirrors_only_latest(mesh, monkeypatch):
    a, b, c = mesh.a, mesh.b, mesh.c
    original = publish(mesh)
    previous = publish(mesh)
    latest = publish(mesh)
    assert a.inbox.store.get(original) is None and a.inbox.store.get(previous)
    assert len(a.inbox.store.list()) == 2
    monkeypatch.setattr(wire, "MAX_RECORDS", 2)
    mesh.records.insert(0, mesh.records[0])
    # A full early window with only bad offers must not hide a later revision.
    mesh.records[0]["holochain_agent_pubkey"] = "wrong"
    b.inbox.sync({a.head.agent})
    assert not b.requests
    b.inbox.sync({a.head.agent})
    assert b.received.wait(5), b.inbox.errors
    assert b.requests == [(a.name, latest)]
    exchange = wire.Exchange(b.head, b.shared)
    assert exchange.receive(b, mesh.cancel) is None
    assert exchange.receive(b, mesh.cancel)[0]["contribution_id"] == latest
    monkeypatch.setattr(wire, "MAX_RECORDS", 1024)
    monkeypatch.setattr(wire, "MAX_REQUESTS", 1)
    c.head.train(5, 1, mesh.cancel)
    latest_c = publish(mesh, c)
    b.received.clear()
    b.inbox.sync({a.head.agent, c.head.agent})
    assert b.received.wait(5), b.inbox.errors
    assert b.requests[-1] == (c.name, latest_c)
    assert exchange.receive(b, mesh.cancel)[0]["agent_id"] == c.head.agent
    assert exchange.receive(b, mesh.cancel) is None
    mesh.cancel.set()
    with pytest.raises(InterruptedError):
        exchange.receive(b, mesh.cancel)


def test_expert_replication_requires_explicit_evolution_mode():
    with pytest.raises(ValueError, match="requires local evolution"):
        peer.run_peer_node(identity_path="missing", base_run=None, shared_dir="missing",
                           incoming_dir="missing", trusted_agent_ids=set(), holochain=None, experts=True)
