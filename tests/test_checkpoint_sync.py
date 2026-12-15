import json
import queue
import threading
import time
from base64 import b64encode
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from velveteen.checkpoint import save_checkpoint
from velveteen.checkpoint_sync import CHUNK_BYTES, CheckpointSync
from velveteen.dataset import sha256_bytes
from velveteen.config import ModelConfig
from velveteen.generations import ActiveModelRegistry, model_identity, sign_approval
from velveteen.identity import create_identity
from velveteen.model import VelveteenLM
from velveteen.synchronization import SyncPolicy
from velveteen.tokenizer import ByteBPETokenizer


class Votes:
    def __init__(self):
        self.parents = {}

    def add(self, manifest, approvals):
        rows = self.parents.setdefault(manifest["parent_model_id"], [])
        rows.extend({"envelope_json": json.dumps({"manifest": manifest, "approval": vote})} for vote in approvals)

    def call(self, operation, *, parent_model_id):
        assert operation == "list-generation-votes"
        return self.parents.get(parent_model_id, [])


def test_checkpoint_sync_authenticates_lineage_and_resumes(tmp_path):
    torch.set_num_threads(1)
    tokenizer = ByteBPETokenizer.train(["Checkpoint fixtures"], vocab_size=280)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=8, d_model=16, n_layers=1, n_heads=2)
    model = VelveteenLM(config)
    dataset = "sha256:" + "1" * 64
    keys = [tmp_path / name for name in ("validator-a", "validator-b", "unknown")]
    members = [create_identity(key)["agent_id"] for key in keys]

    def save(name, parent_checkpoint=None):
        target = tmp_path / name
        tokenizer.save(target / "tokenizer.json")
        save_checkpoint(target, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, config, {},
                        tokenizer.tokenizer_id, dataset, dataset, {}, [parent_checkpoint] if parent_checkpoint else [])
        return target

    seed = save("seed")
    validator = ActiveModelRegistry(tmp_path / "validator.json")
    original = validator.initialize(seed, set(members[:2]), [dataset])
    policy = SyncPolicy.from_registry(original)
    assert policy == SyncPolicy.parse(policy.export())
    receiver_registry = ActiveModelRegistry(tmp_path / "consumer.json")
    provider = CheckpointSync(validator, policy, tmp_path / "provider")
    consumer = CheckpointSync(receiver_registry, policy, tmp_path / "consumer", provide=False)
    votes = Votes()
    parent = original["active"]

    def candidate(label, parent):
        with torch.no_grad():
            next(model.parameters()).add_(0.1)
        directory = save(label, parent["checkpoint_id"])
        manifest = model_identity(directory, parent["model_id"])
        manifest.pop("checkpoint_id")
        manifest.update(generation=parent["generation"] + 1, policy="unanimous-pilot-v1",
                        evaluation_dataset_ids=[dataset], aggregation="uniform-mean-model-delta-v1",
                        contributors=[{"agent_id": agent, "contribution_id": "sha256:" + digit * 64}
                                      for agent, digit in zip(members, "ab")])
        losses = [{"dataset_id": dataset, "parent_loss": 2.0, "candidate_loss": 1.0}]
        return directory, manifest, [sign_approval(manifest, key, losses) for key in keys]

    one, first, signatures = candidate("first", parent)
    damaged = {**signatures[1], "signature": "00" * 64}
    votes.add(first, [signatures[0], signatures[2], damaged])
    wrong_tokenizer = {**first, "tokenizer_id": "sha256:" + "0" * 64}
    with pytest.raises(ValueError, match="pinned lineage"):
        policy.check_manifest(wrong_tokenizer, policy.seed)
    assert policy.discover(votes, []) == []
    votes.add(first, signatures[1:2])
    parent = validator.activate(one, first, signatures[:2])
    two, latest, signatures = candidate("second", parent)
    votes.add(latest, signatures[:2])
    verified = policy.discover(votes, [])
    assert [row["manifest"]["model_id"] for row in verified] == [first["model_id"], latest["model_id"]]
    validator.activate(two, latest, signatures[:2])
    assert provider.tick(votes)["generation"] == 2

    publication = provider.served[latest["model_id"]]
    inventory = publication["inventory"]
    requests = []

    def pull(client, peer, model_id, kind, payload=""):
        if kind == "inventory":
            return json.dumps(inventory)
        name, index = json.loads(payload)
        requests.append((name, index))
        return b64encode(publication["paths"][name].read_bytes()[index * CHUNK_BYTES:(index + 1) * CHUNK_BYTES]).decode()

    def interrupt(*args):
        if len(requests) == 1:
            raise TimeoutError("test disconnect")
        return pull(*args)

    with patch.object(consumer, "_pull", side_effect=interrupt):
        with pytest.raises(TimeoutError):
            consumer._receive(votes, "provider", latest, inventory)
    assert not receiver_registry.path.exists()
    partial, = consumer.directory.glob(".partial-*")
    assert (partial / "metadata.json").read_bytes() == publication["paths"]["metadata.json"].read_bytes()
    with patch.object(consumer, "_pull", return_value=""):
        assert consumer.tick(votes) is None
        status = json.loads(receiver_registry.path.with_suffix(".sync-status.json").read_text())
        assert status["status"] == "provider_unavailable"

    oversize = {**inventory, "model.safetensors": {"size": consumer.limit + 1}}
    with pytest.raises(ValueError, match="transfer size|file size|descriptor"):
        consumer._receive(votes, "provider", latest, oversize)

    consumer.providers = {"provider": {"holochain_agent_pubkey": "provider"}}
    with patch.object(consumer, "_pull", return_value=b64encode(b"corrupt").decode()):
        with pytest.raises(ValueError, match="chunk integrity"):
            consumer._receive(votes, "provider", latest, inventory)
    assert not receiver_registry.path.exists()
    consumer.authorized = {"provider"}
    consumer.handle({"from_agent": "provider", "message": {"kind": "chunk_request", "payload": "[]",
                     "model_id": "../checkpoint", "request_id": "a" * 32}})
    assert consumer.requests.empty()
    with patch.object(consumer, "_pull", side_effect=pull):
        active = consumer.tick(votes)
        assert active["model_id"] == latest["model_id"]
        assert requests.count(("metadata.json", 0)) == 1
        assert len(receiver_registry.read()["history"]) == 2
        receiver_registry.path.unlink()
        (Path(active["run"]) / "model.safetensors").unlink()
        # A corrupt completed directory cannot shadow a fresh copy.
        assert consumer.tick(votes)["model_id"] == latest["model_id"]
        assert receiver_registry.path.exists()

    _, fork, signatures = candidate("fork", parent)
    votes.add(fork, signatures[:2])
    with pytest.raises(ValueError, match="conflicting unanimous"):
        policy.discover(votes, verified)


def test_provider_workers_share_one_chunk_bandwidth_budget(tmp_path):
    registry = ActiveModelRegistry(tmp_path / "active.json")
    policy = SyncPolicy({}, frozenset(), ())
    for limit in (0, 5):
        with pytest.raises(ValueError, match="limits"):
            CheckpointSync(registry, policy, tmp_path / "cache", upload_workers=limit)
    provider = CheckpointSync(registry, policy, tmp_path / "cache", upload_workers=2,
                              bytes_per_second=CHUNK_BYTES * 4)
    data = b"x" * CHUNK_BYTES
    source = tmp_path / "chunk"
    source.write_bytes(data)
    model = "sha256:" + "a" * 64
    provider.served[model] = {"paths": {"model.safetensors": source},
                              "inventory": {"model.safetensors": {"chunks": [sha256_bytes(data)]}}}
    provider.authorized = {"one", "two"}
    replies = queue.Queue()

    class Client:
        def call(self, operation, *, remote_agent_pubkey, message):
            replies.put((remote_agent_pubkey, message))

    for number, peer in enumerate(("one", "two")):
        provider.handle({"from_agent": peer, "message": {"request_id": f"{number:032x}", "model_id": model,
                         "kind": "chunk_request", "payload": '["model.safetensors",0]'}})
    stop = threading.Event()
    start = time.monotonic()
    workers = provider.start_provider(Client(), stop)
    try:
        assert len(workers) == 2
        results = [replies.get(timeout=5) for _ in workers]
        assert time.monotonic() - start >= 2 * len(data) / provider.rate
        assert {sender for sender, _ in results} == provider.authorized
        for _, reply in results:
            assert reply["kind"] == "chunk_response"
            assert reply["payload"] == b64encode(data).decode()
    finally:
        stop.set()
        for worker in workers:
            worker.join(timeout=3)
            assert not worker.is_alive()
