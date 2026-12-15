import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

import pytest
import torch
from cryptography.exceptions import InvalidSignature

from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import prepare_dataset
from velveteen.generations import ActiveModelRegistry, signing_record, verify_approvals
from velveteen.identity import agent_id_from_public_key, create_identity
from velveteen.learning import Learning
from velveteen.model import VelveteenLM
from velveteen.server import LocalHTTPServer
from velveteen.synchronization import RoundPolicy, SyncPolicy
from velveteen.tokenizer import ByteBPETokenizer


def test_training_interrupt_restart_and_uncertain_publication(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    key = tmp_path / "contributor"
    create_identity(key)
    training = tmp_path / "training"
    text = tmp_path / "lessons.txt"
    text.write_text("\n\n".join(f"Harbour log {i}. " + "The ships return at dawn. " * 7 for i in range(12)))
    prepare_dataset(text, training, "Original restart test fixture", "CC0-1.0")
    tokenizer = ByteBPETokenizer.train(["Harbour log"], vocab_size=280)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=16, d_model=16, n_layers=1, n_heads=2)
    seed = tmp_path / "seed"
    tokenizer.save(seed / "tokenizer.json")
    model = VelveteenLM(config)
    data_id = "sha256:" + "1" * 64
    save_checkpoint(seed, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, config, {},
                    tokenizer.tokenizer_id, data_id, data_id, {}, [])
    registry = ActiveModelRegistry(tmp_path / "active.json")
    members = {create_identity(tmp_path / name)["agent_id"] for name in ("a", "b")}
    state = registry.initialize(seed, members, [data_id], round_policy=RoundPolicy())
    policy = SyncPolicy.from_registry(state)
    original = policy.export()
    assert original["round_policy"].pop("reconcile_partial") is True
    legacy = SyncPolicy.parse(original)
    assert legacy.export() == original and not legacy.rounds.reconcile_partial
    assert SyncPolicy.parse(policy.export()).rounds.reconcile_partial
    parent = state["active"]["model_id"]
    root = tmp_path / "learning"
    shared = tmp_path / "shared"
    marker = registry.path.with_suffix(".paused")
    client = SimpleNamespace(local_agent_pubkey=lambda: "conductor", list_contributions=lambda parent: [],
                             call=lambda *args, **kwargs: [])

    def restart():
        return Learning(registry.path, key, training, [], root, 3, 1, 0, 15, sync_policy=policy)

    original = torch.optim.AdamW.step

    def pause_after_step(*args, **kwargs):
        result = original(*args, **kwargs)
        marker.touch()
        return result

    publish = Mock(side_effect=[TimeoutError("disconnected after sending"), {"already_published": True}])
    monkeypatch.setattr("velveteen.learning.publish_contribution_bundle", publish)
    with patch.object(torch.optim.AdamW, "step", pause_after_step):
        restart().tick(client, shared)
    status = registry.path.with_suffix(".learning-status.json")
    assert json.loads(status.read_text())["status"] == "paused"
    assert not (root / parent[7:] / "local-update").exists()
    assert not signing_record(key, parent, "submission")
    restart().tick(client, shared)
    assert not publish.called
    marker.unlink()
    with pytest.raises(TimeoutError, match="disconnected"):
        restart().tick(client, shared)
    saved = signing_record(key, parent, "submission")
    assert saved and not (root / parent[7:] / "published").exists()
    with patch("velveteen.learning.create_contribution", side_effect=AssertionError("duplicate training")):
        restart().tick(client, shared)
        restart().tick(client, shared)
    assert publish.call_count == 2 and publish.call_args_list[0] == publish.call_args_list[1]
    assert json.loads(status.read_text())["contribution_id"] == saved
    assert not registry.read()["history"]


def test_dashboard_retains_local_decisions_and_distinguishes_signed_results(tmp_path):
    record = json.loads((Path(__file__).parents[1] / "evidence/dynamic-v4-linux.json").read_text())
    manifest = record["manifest"]
    members = {agent_id_from_public_key(bytes.fromhex(r["public_key"])) for r in record["approvals"]}
    verify_approvals(manifest, record["approvals"], members)
    with pytest.raises(ValueError, match="both trusted"):
        verify_approvals(manifest, record["approvals"][:1], members)
    altered = json.loads(json.dumps(record["approvals"]))
    next(iter(altered[0]["individual"].values()))[0]["candidate_loss"] = 0.1
    with pytest.raises(InvalidSignature):
        verify_approvals(manifest, altered, members)
    registry = ActiveModelRegistry(tmp_path / "active.json")
    parent = manifest["parent_model_id"]
    event = {"action": "activate", "model": manifest, "manifest": manifest, "approvals": record["approvals"]}
    state = {"version": 1, "active": manifest, "history": [event]}
    registry._write(state)
    accepted = manifest["contributors"][0]
    rejected = "sha256:" + "a" * 64
    root = tmp_path / parent[7:]
    root.mkdir()
    (root / "evaluations.json").write_text(json.dumps({"entries": {
        accepted["contribution_id"]: {"agent": accepted["agent_id"], "status": "accepted"},
        rejected: {"agent": "outsider", "status": "rejected", "reason": "expired"},
    }}))
    recent = Learning._recent_decisions(SimpleNamespace(root=tmp_path, retention=3), state)
    registry.path.with_suffix(".learning-status.json").write_text(json.dumps({"recent_decisions": recent}))
    server = LocalHTTPServer(0, None, tmp_path / "network.json", model_registry=registry)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/api/learning"
        for paused in (True, False):
            request = Request(url, data=json.dumps({"paused": paused}).encode(),
                              headers={"Content-Type": "application/json"})
            with urlopen(request, timeout=5) as response:
                assert json.load(response)["paused"] is paused
            with urlopen(url, timeout=5) as response:
                body = json.load(response)
            assert body["paused"] is paused and body["model_id"] == manifest["model_id"]
            assert body["history"][0]["contributors"] == manifest["contributors"]
            assert {r["validator"] for r in body["history"][0]["evaluations"]} == members
            decision, = body["worker"]["recent_decisions"][parent]
            assert decision["contribution_id"] == rejected and decision["reason"] == "expired"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
