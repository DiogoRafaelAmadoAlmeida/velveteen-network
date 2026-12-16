import torch

from velveteen.config import ModelConfig
from velveteen.model import VelveteenLM


def test_model_shapes_parameter_count_and_causal_attention():
    torch.manual_seed(2)
    model = VelveteenLM(ModelConfig(vocab_size=300, context_length=16, d_model=32, n_layers=2, n_heads=4))
    model.eval()
    first = torch.tensor([[1, 4, 5, 6, 7, 8]])
    altered_future = torch.tensor([[1, 4, 5, 6, 11, 12]])
    with torch.inference_mode():
        logits_a = model(first)
        logits_b = model(altered_future)
    assert logits_a.shape == (1, 6, 300)
    assert torch.allclose(logits_a[:, :4], logits_b[:, :4], atol=1e-6)
    assert model.parameter_count() == model.parameter_count(trainable_only=True)
    assert model.parameter_count() > 0


def test_generation_respects_context_and_sampling_limits():
    model = VelveteenLM(ModelConfig(vocab_size=300, context_length=8, d_model=32, n_layers=1, n_heads=4))
    ids = model.generate([257, 65], max_new_tokens=5, top_k=5, top_p=0.9,
                         generator=torch.Generator().manual_seed(7))
    assert 2 <= len(ids) <= 7
    assert all(0 <= token < 300 for token in ids)


def test_streamed_generation_matches_regular_generation_and_can_stop():
    import threading

    model = VelveteenLM(ModelConfig(vocab_size=300, context_length=16, d_model=32, n_layers=1, n_heads=4))
    regular = model.generate([1, 2], max_new_tokens=5, generator=torch.Generator().manual_seed(23), eos_id=-1)
    streamed = [1, 2] + list(model.generate_tokens(
        [1, 2], max_new_tokens=5, generator=torch.Generator().manual_seed(23), eos_id=-1,
    ))
    assert streamed == regular

    cancelled = threading.Event()
    cancelled.set()
    assert list(model.generate_tokens([1], max_new_tokens=5, cancellation_event=cancelled)) == []
