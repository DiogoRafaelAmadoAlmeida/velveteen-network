"""Pipeline tests use local function doubles only. Real peers use the native drill."""
from pathlib import Path
import math
import pytest
import torch
from torch.nn.functional import cross_entropy

from velveteen import enrollment as en
from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig
from velveteen.identity import create_identity
from velveteen.model import VelveteenLM
from velveteen.model_parallel import Pipeline, Worker, placement
from velveteen.parallel_layers import weight_bytes
from velveteen.parallel_worker import encode
from velveteen.tokenizer import ByteBPETokenizer


class Calls:
    def __init__(self, owner, remotes):
        self.agent_id, self.remotes = owner, remotes
        self.fail = set()
        self.events = []

    def refresh(self):
        return {k: {} for k in self.remotes}

    def call(self, agent_id, op, meta, data=b"", *, timeout=None):
        self.events.append((agent_id, op))
        if (agent_id, op) in self.fail:
            raise TimeoutError("simulated network loss")
        return self.remotes[agent_id].handle(self.agent_id, op, meta, data)


@pytest.fixture
def lab(tmp_path):
    torch.manual_seed(48)
    tok = ByteBPETokenizer.train(["Once upon a time. " * 20], vocab_size=280)
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=5, n_heads=4, context_length=16)
    model = VelveteenLM(cfg)
    root = tmp_path / "source"
    tok.save(root / "tokenizer.json")
    save_checkpoint(root, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, cfg, {},
                    tok.tokenizer_id, "training", "data", {})
    ids = torch.randint(0, cfg.vocab_size, (2, 14))
    identity = tmp_path / "key"
    owner = create_identity(identity)["agent_id"]
    def session(remotes=2, copies=1, budget=256*1024, learning=True):
        peers = {en.digest(["worker", i]): Worker(tmp_path / str(i), budget, allow_training=learning)
                 for i in range(remotes)}
        worker = Worker(tmp_path / "local", budget, allow_training=learning)
        wire = Calls(owner, peers)
        return Pipeline(tmp_path / "line", identity, worker, wire, copies=copies)
    return session, root, model.eval(), ids[:, :-1], ids[:, 1:]


@pytest.mark.parametrize("peers,copies", [(0, 1), (2, 1), (2, 2)])
def test_exact_distributed_inference_training_and_restart(lab, peers, copies, tmp_path):
    make, root, dense, ids, targets = lab
    budget = 256*1024 if peers else 384*1024
    session = make(peers, copies, budget)
    state = session.import_run(root)
    assert state["weight_bytes"] == dense.parameter_count()*4
    assert len(state["assigned_bytes"]) == 1+peers
    assert state["replica_bytes"] == (copies-1)*state["weight_bytes"]
    assert all(v <= budget for v in state["assigned_bytes"].values())
    if peers:
        assert budget < state["weight_bytes"] and set(x[0] for x in state["placements"]) == set(state["assigned_bytes"])
    old = dense(ids)
    torch.testing.assert_close(session.logits(ids), old, rtol=0, atol=0)
    loss = cross_entropy(old.flatten(0, 1), targets.flatten())
    loss.backward()
    with torch.no_grad():
        for p in dense.parameters():
            p.add_(p.grad, alpha=-.01)
    assert session.train_step(ids, targets, lr=.01) == float(loss.detach())
    if peers:
        assert any(op == "backward" for _, op in session.wire.events)
    assert session.describe()["generation"] == 1
    assert not session.worker.tapes and not any(w.tapes for w in session.wire.remotes.values())
    torch.testing.assert_close(session.logits(ids), dense(ids), rtol=0, atol=0)
    session.close()
    # Withhold the monolithic source before restarting.
    root.rename(tmp_path / "withheld")
    restored = make(peers, copies, budget)
    restored.restore()
    torch.testing.assert_close(restored.logits(ids), dense(ids), rtol=0, atol=0)
    restored.rollback()
    torch.testing.assert_close(restored.logits(ids), old, rtol=0, atol=0)


def test_partial_backward_never_changes_serving_revision(lab):
    make, root, model, ids, targets = lab
    pipe = make()
    state = pipe.import_run(root)
    pipe.wire.fail.update((k, "backward") for k in pipe.wire.remotes)
    with pytest.raises(TimeoutError):
        pipe.train_step(ids, targets)
    assert pipe.restore()["revision"] == state["revision"]
    assert not any(w.tapes for w in pipe.wire.remotes.values())
    assert torch.equal(pipe.logits(ids), model(ids))


def test_replica_recovery_fail_closed_and_fresh_assignment(lab):
    make, root, model, ids, _ = lab
    pipe = make(copies=2)
    state = pipe.import_run(root)
    peers = list(pipe.wire.remotes)
    gone = peers[0]
    del pipe.wire.remotes[gone]
    assert torch.equal(pipe.logits(ids), model(ids))
    with pytest.raises(ValueError, match="insufficient"):
        pipe.rebalance()
    assert pipe.describe()["revision"] == state["revision"]
    pipe.wire.remotes.clear()
    with pytest.raises(RuntimeError, match="stage"):
        pipe.logits(ids)


def test_growing_the_pool_moves_weights_without_changing_model(lab, tmp_path):
    make, root, model, ids, _ = lab
    pipe = make(remotes=0, budget=512*1024)
    state = pipe.import_run(root)
    assert pipe.worker.current_bytes == state["weight_bytes"]
    for i in range(1, 8):
        other = Worker(tmp_path / ("join" + str(i)), 512*1024, allow_training=True)
        pipe.wire.remotes[en.digest(["extra", i])] = other
        updated = pipe.rebalance()
        assert len(updated["assigned_bytes"]) == i+1
        assert updated["model_id"] == state["model_id"]
        assert other.current_bytes and pipe.worker.current_bytes < state["weight_bytes"]
        assert torch.equal(pipe.logits(ids), model(ids))


def test_rejected_candidate_and_tamper_leave_current_model_alone(lab, monkeypatch):
    make, root, model, ids, targets = lab
    pipe = make()
    state = pipe.import_run(root)
    values = iter([1., 1.01])
    monkeypatch.setattr(pipe, "_evaluate", lambda *args: next(values))
    pipe.train_step(ids, targets, holdout=lambda: [(ids, targets)])
    assert not pipe.last["accepted"] and pipe.describe()["revision"] == state["revision"]
    assert torch.equal(pipe.logits(ids), model(ids))
    record = pipe.root / (state["revision"][7:] + ".json")
    record.write_text(record.read_text().replace('"generation":0', '"generation":1'))
    with pytest.raises(ValueError, match="signature"):
        pipe.restore()


def test_stagewise_creation_never_requires_the_model_on_any_host(lab, monkeypatch):
    make, root, dense, ids, _ = lab
    pipe = make()
    def forbidden(*args, **kwargs):
        pytest.fail("tried to create a complete model")
    monkeypatch.setattr(VelveteenLM, "__init__", forbidden)
    state = pipe.initialize(dense.config, ByteBPETokenizer.load(root / "tokenizer.json"), seed=37)
    assert state["capacity_bytes"] > state["weight_bytes"] > pipe.worker.budget
    assert torch.isfinite(pipe.logits(ids)).all()
    assert isinstance(pipe.generate("Once upon a time", 3), str)


def test_memory_caps_and_consent(lab):
    make, root, model, ids, targets = lab
    with pytest.raises(ValueError, match="memory"):
        make(remotes=0).import_run(root)
    pipe = make(learning=False)
    state = pipe.import_run(root)
    with pytest.raises(ValueError, match="opt-in"):
        pipe.train_step(ids, targets)
    i = 1
    peer = state["placements"][i][0]
    with pytest.raises(ValueError, match="consent"):
        pipe._call(peer, "forward", pipe._meta(i, state["digests"][i], step=en.digest("train")),
                   encode(torch.zeros(1, 1, model.config.d_model)))
    assert math.isfinite(float(pipe.logits(ids).sum()))


def test_growth_preserves_predictions_learns_and_rolls_back(lab, tmp_path):
    make, root, model, ids, targets = lab
    pipe = make(0, copies=0, budget=384*1024)
    pipe.progressive = True
    first = pipe.import_run(root)
    assert pipe.rebalance()["layers"] == model.config.n_layers
    key = en.digest(["new"])
    pipe.wire.remotes[key] = Worker(tmp_path / "joined", pipe.worker.budget, allow_training=True)
    grown = pipe.rebalance()
    assert grown["layers"] == first["layers"] + 1 and grown["growth_peak"] == 2
    assert grown["digests"][:-1] == first["digests"]
    assert torch.equal(pipe.logits(ids), model(ids))
    assert pipe.rebalance()["revision"] == grown["revision"]
    pipe.train_step(ids, targets)
    assert pipe.describe()["digests"][-1] != grown["digests"][-1]
    assert not torch.equal(pipe.logits(ids), model(ids))
    assert pipe.restore()["generation"] == 1
    assert pipe.rollback()["model_id"] == grown["model_id"]
    # Re-open after intervening growth without reusing stale module/config caches.
    pipe.restore()
    assert torch.equal(pipe.logits(ids), model(ids))
    with pytest.raises(ValueError, match="insufficient"):
        pipe.grow(256)
    assert pipe.describe()["model_id"] == grown["model_id"]


def test_growth_rollback_and_failure_are_atomic(lab, monkeypatch):
    make, root, model, ids, _ = lab
    pipe = make()
    first = pipe.import_run(root)
    with monkeypatch.context() as m:
        put = pipe._install
        def fail(i, *args):
            if i > model.config.n_layers:
                raise TimeoutError("offline")
            return put(i, *args)
        m.setattr(pipe, "_install", fail)
        with pytest.raises(TimeoutError):
            pipe.grow()
    assert pipe.config == model.config and pipe.describe()["revision"] == first["revision"]
    assert pipe.grow(2)["layers"] == model.config.n_layers + 2
    assert torch.equal(pipe.logits(ids), model(ids))
    assert pipe.rollback()["model_id"] == first["model_id"]
    assert pipe.restore()["layers"] == model.config.n_layers
    assert torch.equal(pipe.logits(ids), model(ids))
    with pytest.raises(ValueError, match="batch"):
        pipe.logits(ids.expand(34, 2, ids.size(1)).reshape(68, -1))


def test_missing_remote_candidate_cannot_be_committed(lab):
    make, root, _, ids, labels = lab
    pipe = make(remotes=1)
    first = pipe.import_run(root)
    pipe.wire.fail.update((k, "read") for k in pipe.wire.remotes)
    with pytest.raises(RuntimeError, match="unavailable"):
        pipe.train_step(ids, labels)
    assert pipe.restore()["revision"] == first["revision"]


def test_reclaim_previous_solo_bytes_without_a_reachable_worker(lab, tmp_path):
    make, root, model, ids, _ = lab
    pipe = make(0, budget=512*1024)
    first = pipe.import_run(root)
    pipe.wire.remotes[en.digest(["joined"])] = Worker(tmp_path / "joined", 512*1024, allow_training=True)
    split = pipe.rebalance()
    assert len(split["assigned_bytes"]) == 2
    pipe.wire.remotes.clear()
    recovered = pipe.rebalance()
    assert recovered["model_id"] == first["model_id"]
    assert torch.equal(pipe.logits(ids), model(ids))
