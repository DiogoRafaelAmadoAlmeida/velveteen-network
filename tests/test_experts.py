"""Real CPU training and routing on disposable data, without any peer or service."""
from copy import deepcopy
from dataclasses import replace
import math
from pathlib import Path
from threading import Event

import pytest
import torch

from velveteen import experts
from velveteen.checkpoint import load_checkpoint, save_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import load_prepared_dataset, prepare_dataset
from velveteen.federation import _global_l2_norm, _validation_loss
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer


@pytest.fixture
def sample(tmp_path):
    source = Path(__file__).resolve().parents[1] / "data/examples/seed.txt"
    prepare_dataset(source, tmp_path / "data", "Original Velveteen fixture", "CC0-1.0")
    data = load_prepared_dataset(tmp_path / "data")
    tokenizer = ByteBPETokenizer.train(data.train_documents, vocab_size=300)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, d_model=32, n_layers=1,
                         n_heads=2, context_length=16, dropout=0.25)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(127)
            yield VelveteenLM(config), tokenizer, data
    finally:
        torch.set_num_threads(threads)


def test_solo_learning_improves_held_out_text_and_preserves_dense_training(sample, tmp_path):
    model, tokenizer, data = sample
    # Give the dense optimizer nonempty moments and leave live gradients on the model.
    optimizer = torch.optim.AdamW(model.parameters())
    sampler = torch.Generator().manual_seed(7)
    tokens = torch.randint(0, model.config.vocab_size, (1, 16), generator=sampler)
    model(tokens).square().mean().backward()
    optimizer.step()
    checkpoint = save_checkpoint(tmp_path, model, optimizer, sampler, 1, model.config, {}, tokenizer.tokenizer_id,
                                 data.manifest["dataset_id"], data.manifest_hash, {})
    original = deepcopy(model.state_dict())
    moments = deepcopy(optimizer.state_dict())
    gradients = [p.grad.clone() for p in model.parameters()]
    rng, sampler_rng = torch.get_rng_state(), sampler.get_state()

    cancel = Event()
    state = experts.train_expert(model, tokenizer, data, 10, 135, cancel)
    assert 0 < _global_l2_norm(state) <= experts.MAX_NORM
    assert all(t.dtype == torch.float32 and not t.requires_grad for t in state.values())
    assert state["gate"].abs().sum() > 0 and state["down"].abs().sum() > 0
    # Changing the validation split cannot affect training, even with dropout on the original.
    repeat = experts.train_expert(model, tokenizer, replace(data, validation_documents=[]), 10, 135, cancel)
    torch.testing.assert_close(repeat, state, rtol=0, atol=0)

    baseline = experts.attach(model, [])
    routed = experts.attach(model, [state])
    assert not routed.training and not any(p.requires_grad for p in routed.parameters())
    assert _validation_loss(routed, data, tokenizer) < _validation_loss(baseline, data, tokenizer)
    metrics = experts.losses(model, tokenizer, data, state, cancel)
    assert metrics["perplexity"] == pytest.approx(math.exp(metrics["validation_loss"]))
    assert metrics["train_loss"] < experts.losses(
        model, tokenizer, data, experts.template(model.config), cancel,
    )["train_loss"]
    # A resumed expert and caller-owned tensor mutations cannot change the in-flight model.
    expected = routed(tokens)
    resumed = experts.train_expert(model, tokenizer, data, 3, 42, cancel, previous=state)
    assert not torch.equal(resumed["up"], state["up"])
    torch.testing.assert_close(repeat, state, rtol=0, atol=0)
    state["down"].zero_()
    assert torch.equal(expected, routed(tokens))
    assert not torch.equal(expected, baseline(tokens))
    assert torch.equal(rng, torch.get_rng_state()) and torch.equal(sampler_rng, sampler.get_state())
    assert model.training and model.experts is None and all(p.requires_grad for p in model.parameters())
    torch.testing.assert_close(model.state_dict(), original, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict(), moments, rtol=0, atol=0)
    torch.testing.assert_close([p.grad for p in model.parameters()], gradients, rtol=0, atol=0)

    restored = VelveteenLM(model.config)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    meta = load_checkpoint(tmp_path, restored, restored_optimizer, torch.Generator(), tokenizer.tokenizer_id)
    assert meta["checkpoint_id"] == checkpoint and not any("experts" in k for k in original)
    torch.testing.assert_close(restored_optimizer.state_dict(), moments, rtol=0, atol=0)
    assert torch.equal(restored.eval()(tokens), baseline(tokens))


def test_independent_experts_learn_different_routes_on_the_same_decoder(sample):
    model, tokenizer, data = sample
    # Identical initialization and sampler. Only the repeated training byte changes.
    symbols = "XYZ"
    states = [experts.train_expert(model, tokenizer, replace(data, train_documents=[c * 300]), 10, 135, Event())
              for c in symbols]
    routed = experts.attach(model, states)
    preferred = []

    def observe(mixture, inputs):
        features = torch.nn.functional.layer_norm(inputs[0][:, -1], (model.config.d_model,))
        slots, _ = mixture.route(features)
        preferred.extend(slots[:, 0].tolist())

    routed.experts.register_forward_pre_hook(observe)
    ids = torch.tensor([[ord(c)] * 4 for c in symbols])
    delta = (routed(ids) - experts.attach(model, [])(ids))[:, -1, ids[:, 0]]
    assert preferred == [0, 1, 2]
    assert (delta.diag() > 0).all() and delta.argmax(-1).tolist() == preferred


def test_sparse_token_dispatch_stable_ties_and_no_op_weight(sample):
    model, _, _ = sample
    states = [experts.template(model.config) for _ in range(4)]
    states[0]["gate"][0, 0] = 1
    states[1]["gate"][0, 0] = -1
    states[0]["down_bias"][0] = 1
    states[1]["down_bias"][0] = -1
    for i in (2, 3):
        states[i]["gate_bias"].fill_(0.5)
    mixture = experts.attach(model, states).experts
    calls = []
    for i, member in enumerate(mixture.members):
        member.register_forward_hook(lambda _, args, out, slot=i: calls.append((slot, len(args[0]))))
    x = torch.zeros(1, 2, model.config.d_model)
    x[0, :, 0] = torch.tensor([1.0, -1.0])
    features = torch.nn.functional.layer_norm(x[0], (model.config.d_model,))
    slots, weights = mixture.route(features)
    assert slots.tolist() == [[0, 2], [1, 2]]
    assert (weights > 0).all() and (weights.sum(-1) < 1).all()
    delta = mixture(x) - x
    assert calls == [(0, 1), (1, 1), (2, 2)]
    assert delta[0, 0, 0] > 0 > delta[0, 1, 0]
    assert (delta.abs() <= 0.5 * x.square().mean(-1, keepdim=True).sqrt()).all()
    _, solo = experts.attach(model, states[:1]).experts.route(features)
    assert solo[0, 0] > 0.5 > solo[1, 0]


def test_stop_prevents_partial_results_and_conversations_are_excluded(sample, monkeypatch):
    model, tokenizer, data = sample
    stop = Event()
    previous = experts.template(model.config)
    with pytest.raises(ValueError, match="plain text"):
        experts.train_expert(model, tokenizer, replace(data, train_conversations=[]), 1, 4, stop)
    step = torch.optim.AdamW.step

    def interrupt(*args, **kwargs):
        step(*args, **kwargs)
        stop.set()

    monkeypatch.setattr(torch.optim.AdamW, "step", interrupt)
    with pytest.raises(InterruptedError):
        experts.train_expert(model, tokenizer, data, 1, 4, stop, previous=previous)
    assert stop.is_set() and _global_l2_norm(previous) == 0
    with pytest.raises(InterruptedError):
        experts.train_expert(model, tokenizer, data, 1, 4, stop)
    with pytest.raises(InterruptedError):
        experts.losses(model, tokenizer, data, previous, stop)


def test_reject_incompatible_or_unbounded_experts(sample):
    model, _, _ = sample
    valid = experts.template(model.config)
    for value in (torch.tensor([float("nan")]), torch.tensor([11.0]), torch.zeros(2), torch.ones(1).double()):
        with pytest.raises(ValueError):
            experts.attach(model, [dict(valid, gate_bias=value)])
    with pytest.raises(ValueError, match="names"):
        experts.attach(model, [{}])
    with pytest.raises(ValueError, match="too many"):
        experts.attach(model, [valid] * (experts.MAX_EXPERTS + 1))
