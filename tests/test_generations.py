from pathlib import Path

import pytest
import torch

from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig
from velveteen.generations import ActiveModelRegistry, model_identity, sign_approval
from velveteen.identity import create_identity
from velveteen.model import VelveteenLM
from velveteen.server import LocalHTTPServer, ModelRuntime
from velveteen.tokenizer import ByteBPETokenizer


def test_registry_identity_activation_and_live_runtime_rollback(tmp_path):
    torch.set_num_threads(1)
    tokenizer = ByteBPETokenizer.train(["Velveteen network"], vocab_size=280)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=8, d_model=16, n_layers=1, n_heads=2)
    model = VelveteenLM(config)
    dataset_id = "sha256:" + "1" * 64

    def save(name: str, step: int, parents: list[str], rng: int) -> tuple[Path, str]:
        run = tmp_path / name
        tokenizer.save(run / "tokenizer.json")
        checkpoint_id = save_checkpoint(
            run, model, torch.optim.AdamW(model.parameters()), torch.Generator().manual_seed(rng),
            step, config, {}, tokenizer.tokenizer_id, dataset_id, dataset_id, {}, parents,
        )
        return run, checkpoint_id

    seed, checkpoint = save("seed", 0, [], 1)
    mirror, mirror_id = save("mirror", 0, [], 2)
    assert checkpoint != mirror_id
    assert model_identity(seed)["model_id"] == model_identity(mirror)["model_id"]
    keys = [tmp_path / name for name in ("first", "second")]
    members = {create_identity(key)["agent_id"] for key in keys}
    registry = ActiveModelRegistry(tmp_path / "active.json")
    parent = registry.initialize(seed, members, [dataset_id])["active"]
    with torch.no_grad():
        next(model.parameters()).add_(0.1)
    child, child_checkpoint = save("child", 1, [checkpoint], 3)
    manifest = model_identity(child, parent["model_id"])
    manifest.pop("checkpoint_id")
    manifest.update(
        policy="unanimous-pilot-v1", generation=1, evaluation_dataset_ids=[dataset_id],
        aggregation="uniform-mean-model-delta-v1",
        contributors=[{"agent_id": agent, "contribution_id": "sha256:" + digit * 64}
                      for agent, digit in zip(sorted(members), "ab", strict=True)],
    )
    assert manifest["weight_hash"] != parent["weight_hash"]
    losses = [{"dataset_id": dataset_id, "parent_loss": 2.0, "candidate_loss": 1.9}]
    approvals = [sign_approval(manifest, key, losses) for key in keys]
    with pytest.raises(ValueError, match="both trusted"):
        registry.activate(child, manifest, approvals[:1])
    with pytest.raises(ValueError, match="duplicate validator"):
        registry.activate(child, manifest, [approvals[0]] * 2)
    server = LocalHTTPServer(0, ModelRuntime.load(seed), tmp_path / "network.json", model_registry=registry)
    try:
        assert server.runtime.metadata["checkpoint_id"] == checkpoint
        registry.activate(child, manifest, approvals)
        assert registry.activate(child, manifest, approvals)["checkpoint_id"] == child_checkpoint
        assert len(registry.read()["history"]) == 1
        assert ActiveModelRegistry(registry.path).read()["active"]["checkpoint_id"] == child_checkpoint
        assert server.runtime.metadata["checkpoint_id"] == child_checkpoint
        from velveteen.checkpoint import resolve_checkpoint

        model_path = resolve_checkpoint(child) / "model.safetensors"
        model_path.write_bytes(model_path.read_bytes() + b"corruption")
        assert ModelRuntime.load_active(registry, registry.read()["active"]).metadata["checkpoint_id"] == checkpoint
        assert registry.read()["history"][-1]["reason"] == "corrupt_checkpoint"
        assert server.runtime.metadata["checkpoint_id"] == checkpoint
    finally:
        server.server_close()


def test_approval_is_bound_to_exact_manifest_and_metrics(tmp_path):
    from cryptography.exceptions import InvalidSignature

    from velveteen.generations import verify_approval_signature

    key = tmp_path / "validator"
    member = create_identity(key)["agent_id"]
    manifest = {"model_id": "sha256:" + "a" * 64}
    losses = [{"parent_loss": 2.0, "candidate_loss": 1.0}]
    vote = sign_approval(manifest, key, losses)
    assert verify_approval_signature(manifest, vote) == member
    with pytest.raises(InvalidSignature):
        verify_approval_signature({"model_id": "sha256:" + "b" * 64}, vote)
    with pytest.raises(InvalidSignature):
        verify_approval_signature(manifest, {**vote, "losses": [{"candidate_loss": 0.1}]})
