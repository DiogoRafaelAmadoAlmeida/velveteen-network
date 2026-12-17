"""Disposable checkpoints and validator keys. No Holochain connection is needed."""

import fcntl
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from velveteen import pilot_head
from velveteen.checkpoint import resolve_checkpoint, save_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import canonical_json, sha256_bytes
from velveteen.generations import ActiveModelRegistry, model_identity, sign_approval
from velveteen.identity import create_identity
from velveteen.model import VelveteenLM
from velveteen.pilot_head import PilotHead
from velveteen.synchronization import DYNAMIC_POLICY, RoundPolicy, SyncPolicy
from velveteen.tokenizer import ByteBPETokenizer


def write(path, value):
    path.write_bytes(canonical_json(value) + b"\n")


class Fixture:
    def __init__(self, base):
        self.root = base / "pilot"
        self.root.mkdir()
        self.registry = ActiveModelRegistry(self.root / "active.json")
        self.keys = [base / "first", base / "second"]
        self.members = {create_identity(key)["agent_id"] for key in self.keys}
        self.dataset = "sha256:" + "1" * 64
        self.tokenizer = ByteBPETokenizer.train(["pilot"], vocab_size=280)
        config = ModelConfig(vocab_size=self.tokenizer.vocab_size, context_length=8, d_model=16, n_layers=1, n_heads=2)
        self.model = VelveteenLM(config)
        self.seed = self.save("seed", 0, [])
        self.pin = {**model_identity(self.seed), "generation": 0}
        write(self.root / "seed.json", self.pin)

    def reader(self):
        return PilotHead(self.root, self.seed)

    def save(self, label, step, parents):
        run = self.root.parent / label
        self.tokenizer.save(run / "tokenizer.json")
        save_checkpoint(run, self.model, torch.optim.AdamW(self.model.parameters()), torch.Generator(), step,
                        self.model.config, {}, self.tokenizer.tokenizer_id, self.dataset, self.dataset, {}, parents)
        return run

    def provision(self, *, dynamic=True):
        state = self.registry.initialize(self.seed, self.members, [self.dataset],
                                         round_policy=RoundPolicy() if dynamic else None)
        self.policy = SyncPolicy.from_registry(state)
        self.trust(self.policy.export())
        return state

    def trust(self, policy):
        write(self.root / "policy.json", policy)
        (self.root / "policy.sha256").write_text("sha256:" + sha256_bytes(canonical_json(policy)) + "\n")

    def candidate(self, label):
        parent = self.registry.read()["active"]
        with torch.no_grad():
            next(self.model.parameters()).add_(0.1)
        generation = parent["generation"] + 1
        run = self.save(label, generation, [parent["checkpoint_id"]])
        manifest = model_identity(run, parent["model_id"])
        manifest.pop("checkpoint_id")
        rows = [{"agent_id": agent, "contribution_id": "sha256:" + digit * 64}
                for agent, digit in zip(sorted(self.members), "ab", strict=True)]
        manifest.update(generation=generation, contributors=rows, policy=DYNAMIC_POLICY,
                        evaluation_dataset_ids=[self.dataset], round_policy=self.policy.rounds.export(),
                        aggregation="uniform-mean-model-delta-v1")
        losses = [{"dataset_id": self.dataset, "parent_loss": 2.0, "candidate_loss": 1.8}]
        individual = {row["contribution_id"]: losses for row in rows}
        return run, manifest, [sign_approval(manifest, key, losses, individual) for key in self.keys]

    def advance(self, label):
        return self.registry.activate(*self.candidate(label))


@pytest.fixture
def pilot(tmp_path):
    return Fixture(tmp_path)


def test_pinned_seed_and_later_provisioning_under_shared_publication_lock(pilot):
    reader = pilot.reader()
    assert reader.path == pilot.registry.path and reader.lock_path == pilot.registry.lock_path
    with reader.lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        state = reader.read()
        assert state["pilot_status"] == "waiting_for_policy" and reader.policy is None
        assert state["active"] == {**pilot.pin, "run": str(pilot.seed.resolve())}
        assert state["history"] == []
    initial = pilot.provision()
    assert reader.policy == pilot.policy
    assert reader.read()["pilot_status"] == "seed"
    first = pilot.advance("one")
    assert reader.read()["active"] == first
    second = pilot.advance("two")
    state = reader.read()
    assert state["active"] == second and state["pilot_status"] == "approved"
    assert len(state["history"]) == 2
    state["active"]["generation"] = 99
    assert reader.read()["active"] == second
    assert pilot.reader().read()["active"] == second
    pilot.registry._write(initial)
    with pytest.raises(ValueError):
        pilot.reader().read()


def test_replay_preserves_seed_and_pin_before_approval(pilot):
    reader = pilot.reader()
    reader.read()
    run = pilot.save("other-seed", 0, [])
    write(pilot.root / "seed.json", {**model_identity(run), "generation": 0})
    with pytest.raises(ValueError):
        PilotHead(pilot.root, run).read()


def test_policy_pair_pins_the_seed_before_a_registry_exists(pilot):
    initial = pilot.provision()
    pilot.registry.path.unlink()
    reader = pilot.reader()
    assert reader.policy == pilot.policy and reader.read()["pilot_status"] == "seed"
    pilot.registry._write(initial)
    assert reader.read()["active"] == initial["active"]
    policy = pilot.policy.export()
    policy["members"] = ["sha256:" + digit * 64 for digit in "34"]
    pilot.trust(policy)
    pilot.registry._write({**initial, "members": policy["members"]})
    with pytest.raises(ValueError):
        pilot.reader().read()


@pytest.mark.parametrize("filename", ["head-anchor.lock", "head-anchor.tmp", "head-anchor.json"])
def test_anchor_files_must_not_follow_links(pilot, filename):
    protected = pilot.root.parent / "other-file"
    protected.write_text("unchanged")
    (pilot.root / filename).symlink_to(protected)
    with pytest.raises(ValueError):
        pilot.reader().read()
    assert protected.read_text() == "unchanged"


@pytest.mark.parametrize("filename", ["policy.json", "policy.sha256", "active.json", "seed.json", "head-anchor.json"])
def test_disappearing_provisions_do_not_reset_an_approved_head(pilot, filename):
    pilot.provision()
    pilot.advance("one")
    pilot.reader().read()
    (pilot.root / filename).unlink()
    with pytest.raises(ValueError):
        pilot.reader().read()


def test_incomplete_or_wrong_policy_never_grants_trust(pilot):
    pilot.provision()
    pin = pilot.root / "policy.sha256"
    pin.unlink()
    with pytest.raises(ValueError):
        pilot.reader().read()
    pin.write_text("sha256:" + "0" * 64)
    with pytest.raises(ValueError):
        pilot.reader().read()
    policy = pilot.policy.export()
    policy["members"][0] = policy["members"][1]
    pilot.trust(policy)
    with pytest.raises(ValueError):
        pilot.reader().read()


def test_transfer_or_education_policy_is_not_a_pilot_approval_policy(pilot):
    pilot.provision(dynamic=False)
    with pytest.raises(ValueError):
        pilot.reader().read()
    pilot.trust({**pilot.policy.export(), "schema": 3, "education_policy": {}})
    with pytest.raises(ValueError):
        pilot.reader().read()


@pytest.mark.parametrize("attack", ["signature", "loss", "missing", "model", "from", "active", "previous",
                                   "policy", "regression"])
def test_independent_replay_rejects_bad_registry_even_before_first_anchor(pilot, attack):
    pilot.provision()
    first = pilot.advance("one")
    pilot.advance("two")
    state = pilot.registry.read()
    record = state["history"][0]
    if attack == "signature":
        record["approvals"][0]["signature"] = "ff" * 64
    elif attack == "loss":
        record["approvals"][1]["losses"][0]["candidate_loss"] = 1.7
    elif attack == "missing":
        record["approvals"].pop()
    elif attack == "model":
        record["model"]["weight_hash"] = "sha256:" + "1" * 64
    elif attack == "from":
        record["from"] = first["model_id"]
    elif attack == "active":
        state["active"] = first
    elif attack == "previous":
        state["previous"]["model_id"] = "sha256:" + "f" * 64
    elif attack == "policy":
        state["round_policy"]["collection_seconds"] += 1
    elif attack == "regression":
        old = record["approvals"][0]
        next(iter(old["individual"].values()))[0]["candidate_loss"] = 3.0
        record["approvals"][0] = sign_approval(record["manifest"], pilot.keys[0], old["losses"], old["individual"])
    pilot.registry._write(state)
    with pytest.raises(ValueError):
        pilot.reader().read()


def test_rollback_requires_complete_verified_history_even_after_restart(pilot):
    pilot.provision()
    first = pilot.advance("one")
    pilot.advance("two")
    reader = pilot.reader()
    accepted = reader.read()
    pilot.registry.rollback(first["model_id"])
    rolled = pilot.reader().read()
    assert rolled["active"] == first and rolled["pilot_status"] == "rolled_back"
    assert len(rolled["history"]) == 3
    assert reader.read()["active"] == first
    pilot.registry.rollback(pilot.pin["model_id"])
    assert reader.read()["pilot_status"] == "rolled_back"
    assert reader.read()["active"]["generation"] == 0
    pilot.registry._write(accepted)
    with pytest.raises(ValueError):
        pilot.reader().read()


def test_a_valid_local_checkpoint_cannot_substitute_for_the_signed_weights(pilot):
    pilot.provision()
    first = pilot.advance("one")
    pilot.advance("two")
    state = pilot.registry.read()
    for selected in (state["active"], state["history"][-1]["model"]):
        selected.update(run=first["run"], checkpoint_id=first["checkpoint_id"])
    pilot.registry._write(state)
    with pytest.raises(ValueError, match="weights"):
        pilot.reader().read()


def test_rollback_rejects_tampered_later_approval_before_first_read(pilot):
    pilot.provision()
    first = pilot.advance("one")
    pilot.advance("two")
    pilot.registry.rollback(first["model_id"])
    state = pilot.registry.read()
    state["history"][1]["approvals"].pop()
    pilot.registry._write(state)
    with pytest.raises(ValueError, match="both trusted"):
        pilot.reader().read()


def test_conflicting_valid_fork_and_operator_repin_do_not_erase_history(pilot):
    initial = pilot.provision()
    pilot.advance("one")
    pilot.reader().read()
    pilot.registry._write(initial)
    pilot.advance("other")
    with pytest.raises(ValueError):
        pilot.reader().read()
    state = pilot.registry.read()
    state["members"] = sorted({"sha256:" + digit * 64 for digit in "34"})
    state.update(active=state["seed"], previous=None, history=[])
    pilot.registry._write(state)
    pilot.trust(SyncPolicy.from_registry(state).export())
    with pytest.raises(ValueError):
        pilot.reader().read()


def test_repeated_concurrent_reads_cache_proof_and_reject_modified_weights(pilot):
    pilot.provision()
    approved = pilot.advance("one")
    reader = pilot.reader()
    with patch.object(pilot_head, "_verified_run", wraps=pilot_head._verified_run) as verify:
        with ThreadPoolExecutor(max_workers=4) as threads:
            results = list(threads.map(lambda _: reader.read()["active"], range(12)))
        assert results == [approved] * 12
        assert verify.call_count <= 2
        assert reader.policy == pilot.policy
        assert verify.call_count <= 2
        weights = resolve_checkpoint(Path(approved["run"])) / "model.safetensors"
        contents = weights.read_bytes()
        weights.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
        with pytest.raises(ValueError):
            reader.read()


def test_synchronized_history_can_skip_intermediate_local_checkpoints(pilot):
    initial = pilot.provision()
    pilot.advance("one")
    second = pilot.advance("two")
    chain = [{"manifest": event["manifest"], "approvals": event["approvals"]}
             for event in pilot.registry.read()["history"]]
    pilot.registry._write(initial)
    pilot.registry.install_verified(Path(second["run"]), pilot.policy, chain, initial["active"])
    state = pilot.reader().read()
    assert state["active"] == second and state["pilot_status"] == "approved"
    assert "run" not in state["history"][0]["model"]
