"""Dense reference checks use tiny disposable CPU models and checkpoints."""
from dataclasses import replace
import json

import pytest
import torch
from safetensors.torch import load, save, save_file
from torch.nn import functional as F

from velveteen import checkpoint, parallel_layers
from velveteen.config import ModelConfig
from velveteen.model import DecoderBlock, VelveteenLM
from velveteen.parallel_layers import CheckpointSource, Stage, extract, initial, stages, weight_bytes

CONFIG = ModelConfig(vocab_size=277, context_length=9, d_model=24, n_layers=3,
                     n_heads=3, ff_multiplier=3, dropout=0.25, rope_base=4000.0)


@pytest.fixture
def trained(tmp_path):
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71)
            model = VelveteenLM(CONFIG)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            tokens = torch.randint(0, CONFIG.vocab_size, (2, CONFIG.context_length + 1))
            _loss(model(tokens[:, :-1]), tokens).backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            checkpoint.save_checkpoint(tmp_path, model, optimizer, torch.Generator(), 1, CONFIG,
                                       {}, "tokenizer", "data", "manifest", {})
            yield model.eval(), tokens
    finally:
        torch.set_num_threads(threads)


def _loss(logits, tokens):
    return F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())


def test_trained_layers_match_dense_logits_and_separate_backward_passes(trained, tmp_path):
    model, tokens = trained
    expected = model(tokens[:, :-1])
    _loss(expected, tokens).backward()
    rng = torch.get_rng_state()
    with CheckpointSource(tmp_path) as source:
        path, meta = checkpoint.read_checkpoint_metadata(tmp_path)
        assert source.config == CONFIG and source.path == path
        assert source.checkpoint_id == meta["checkpoint_id"]
        assert source.weight_sha256 == meta["files"]["model.safetensors"]
        assert source.tokenizer_id == meta["tokenizer_id"]
        layers = [Stage(CONFIG, i, source.extract(i)) for i in stages(CONFIG)]
    assert layers[0].dump() == extract(path, 0)
    assert all(not layer.training for layer in layers)
    assert sum(weight_bytes(CONFIG, i) for i in stages(CONFIG)) == 4 * model.parameter_count()
    # Break the graph at every boundary, just as on separate participants.
    outputs = [layers[0].embed(tokens[:, :-1])]
    inputs = []
    for layer in layers[1:]:
        inputs.append(outputs[-1].detach().requires_grad_())
        outputs.append(layer(inputs[-1]))
    inputs.append(outputs[-1].detach().requires_grad_())
    logits = layers[0].project(inputs[-1])
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    _loss(logits, tokens).backward()
    projection_grad = layers[0].token_embedding.weight.grad.clone()
    for output, incoming in reversed(list(zip(outputs, inputs, strict=True))):
        output.backward(incoming.grad)
    # The same matrix now has both the head and the token lookup contributions.
    assert not torch.equal(projection_grad, layers[0].token_embedding.weight.grad)
    params = {name: p for layer in layers for name, p in layer.named_parameters()}
    assert params.keys() == model.state_dict().keys()
    for name, param in model.named_parameters():
        assert params[name].requires_grad and torch.equal(param, params[name])
        torch.testing.assert_close(params[name].grad, param.grad, rtol=0, atol=0)
    assert torch.equal(rng, torch.get_rng_state())


def test_checkpoint_only_materializes_requested_tensors_and_hashes_once(trained, tmp_path, monkeypatch):
    hashed, loaded = [], []
    original_hash = checkpoint.file_sha256
    original_open = parallel_layers.safe_open

    def audit_hash(path):
        hashed.append(path.name)
        return original_hash(path)

    class Reader:
        def __init__(self, path, **kwargs):
            assert path.name == "model.safetensors" and kwargs["backend"] == "pread"
            self.reader = original_open(path, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def get_tensor(self, name):
            loaded.append(name)
            return self.reader.get_tensor(name)

        def keys(self):
            return self.reader.keys()

        def get_slice(self, name):
            return self.reader.get_slice(name)

    monkeypatch.setattr(parallel_layers, "safe_open", Reader)
    monkeypatch.setattr(checkpoint, "file_sha256", audit_hash)
    monkeypatch.setattr(checkpoint, "load_file", lambda *_a, **_kw: pytest.fail("full file loaded"))
    monkeypatch.setattr(VelveteenLM, "__init__", lambda *_a: pytest.fail("full model constructed"))
    with CheckpointSource(tmp_path) as source:
        assert not loaded
        for stage in (2, 0):
            loaded.clear()
            state = load(source.extract(stage))
            assert set(loaded) == state.keys() and len(loaded) == len(state)
            assert all(name.startswith("blocks.1." if stage else ("token_embedding.", "final_norm."))
                       for name in loaded)
        assert sorted(hashed) == ["model.safetensors", "optimizer.safetensors", "runtime.safetensors"]
        model_file = source.path / "model.safetensors"
        with model_file.open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ValueError, match="changed"):
            source.extract(1)
    with pytest.raises(ValueError, match="not open"):
        source.extract(1)
    with pytest.raises(ValueError, match="hash mismatch"):
        extract(tmp_path, 0)


def test_late_stage_starts_independently_without_preceding_layers(monkeypatch):
    config = replace(CONFIG, n_layers=4096, d_model=48)
    blocks = []
    original = DecoderBlock.__init__

    def construct_one(block, config):
        blocks.append(block)
        original(block, config)

    monkeypatch.setattr(VelveteenLM, "__init__", lambda *_a: pytest.fail("full model constructed"))
    monkeypatch.setattr(DecoderBlock, "__init__", construct_one)
    rng = torch.get_rng_state()
    payload = initial(config, 4096, 12)
    earlier = initial(config, 1, 12)
    head = initial(config, 0, 12)
    assert initial(config, 4096, 12) == payload != initial(config, 4096, 13)
    assert not torch.equal(load(earlier)["blocks.0.attention.qkv.weight"],
                           load(payload)["blocks.4095.attention.qkv.weight"])
    assert not blocks
    stage = Stage(config, 4096, payload)
    assert Stage(config, 0, head).dump() == head
    assert stage.dump() == payload and len(blocks) == 1
    assert all(name.startswith("blocks.4095.") for name, _ in stage.named_parameters())
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 for p in stage.parameters())
    assert all(b.device.type == "cpu" for b in stage.buffers())
    assert sum(p.numel() * p.element_size() for p in stage.parameters()) == weight_bytes(config, 4096)
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("damage", ["extra", "rename", "shape", "dtype", "nan", "invalid-offset",
                                    "duplicate", "oversize", "truncated", "random"])
def test_malformed_stage_payloads_are_rejected(damage):
    payload = initial(CONFIG, 0, 3)
    end = int.from_bytes(payload[:8], "little") + 8
    header = json.loads(payload[8:end])
    tensors = load(payload)
    name = "token_embedding.weight"
    if damage == "extra":
        tensors["other"] = torch.empty(0)
    elif damage == "rename":
        tensors["other"] = tensors.pop(name)
    elif damage == "shape":
        tensors[name] = tensors[name].t().contiguous()
    elif damage == "dtype":
        tensors[name] = tensors[name].int()
    elif damage == "nan":
        tensors[name][0, 0] = torch.nan
    if damage in {"extra", "rename", "shape", "dtype", "nan"}:
        payload = save(tensors, metadata=header["__metadata__"])
    elif damage in {"duplicate", "invalid-offset"}:
        if damage == "duplicate":
            key = '"final_norm.bias":'
            raw = payload[8:end].replace(key.encode(), (key + '{},' + key).encode())
        else:
            header[name]["data_offsets"] = [0, 4]
            raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        payload = len(raw).to_bytes(8, "little") + raw + payload[end:]
    elif damage == "oversize":
        payload += bytes(4096)
    elif damage == "truncated":
        payload = payload[:-1]
    elif damage == "random":
        payload = b"x" * len(payload)
    with pytest.raises(ValueError):
        Stage(CONFIG, 0, payload)


def test_metadata_prevents_swapping_equal_shapes_and_invalid_stages():
    payload = initial(CONFIG, 1, 4)
    with pytest.raises(ValueError, match="metadata"):
        Stage(CONFIG, 2, payload)
    with pytest.raises(ValueError, match="metadata"):
        Stage(replace(CONFIG, rope_base=5000.0), 1, payload)
    for index in (-1, 4, True, 1.0):
        with pytest.raises(ValueError, match="stage"):
            initial(CONFIG, index, 1)
    with pytest.raises(ValueError, match="configuration"):
        initial(replace(CONFIG, architecture_version="future"), 1, 1)
    with pytest.raises(ValueError, match="limit"):
        initial(replace(CONFIG, d_model=24576), 1, 1)
    with pytest.raises(ValueError, match="limit"):
        initial(replace(CONFIG, vocab_size=10**9), 0, 1)


def test_source_checks_even_unrequested_layout_and_requested_values(trained, tmp_path):
    model, _ = trained
    path = checkpoint.resolve_checkpoint(tmp_path)
    for wrong_shape in (True, False):
        state = model.state_dict()
        key = "blocks.2.attention.qkv.weight"
        if wrong_shape:
            state[key] = state[key].t().contiguous()
        else:
            state[key] = torch.full_like(state[key], torch.inf)
        save_file(state, path / "model.safetensors")
        # Recompute the manifest so the architecture and value checks are exercised.
        metadata = json.loads((path / "metadata.json").read_bytes())
        metadata["files"]["model.safetensors"] = checkpoint.file_sha256(path / "model.safetensors")
        del metadata["checkpoint_id"]
        metadata["checkpoint_id"] = "sha256:" + checkpoint.sha256_bytes(checkpoint.canonical_json(metadata))
        (path / "metadata.json").write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="layout" if wrong_shape else "non-finite"):
            extract(path, 0 if wrong_shape else 3)


def test_stage_enforces_roles_and_validates_inputs_and_updated_weights():
    head = Stage(CONFIG, 0, initial(CONFIG, 0, 3))
    block = Stage(CONFIG, 1, initial(CONFIG, 1, 3))
    hidden = torch.zeros(1, 3, CONFIG.d_model)
    for ids in (torch.tensor([1]), torch.tensor([[277]]), torch.tensor([[1.0]]),
                torch.zeros(1, 10, dtype=torch.long)):
        with pytest.raises(ValueError, match="token IDs"):
            head.embed(ids)
    for invalid in (hidden.squeeze(), hidden.double(), hidden[..., :-1], hidden + torch.inf):
        with pytest.raises(ValueError, match="hidden"):
            block(invalid)
        with pytest.raises(ValueError, match="hidden"):
            head.project(invalid)
    with pytest.raises(ValueError, match="only stage zero"):
        block.embed(torch.tensor([[1]]))
    with pytest.raises(ValueError, match="only stage zero"):
        block.project(hidden)
    with pytest.raises(ValueError, match="embed or project"):
        head(hidden)
    with torch.no_grad():
        head.token_embedding.weight[0, 0] = torch.nan
    with pytest.raises(ValueError, match="non-finite"):
        head.dump()


def test_stage_cached_during_inference_can_later_train(trained, tmp_path):
    _, tokens = trained
    with torch.inference_mode(), CheckpointSource(tmp_path) as source:
        head = Stage(CONFIG, 0, source.extract(0))
        block = Stage(CONFIG, 1, source.extract(1))
        expected = head.project(block(head.embed(tokens[:, :-1])))
    logits = head.project(block(head.embed(tokens[:, :-1])))
    assert torch.equal(logits, expected)
    _loss(logits, tokens).backward()
    for layer in (head, block):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
