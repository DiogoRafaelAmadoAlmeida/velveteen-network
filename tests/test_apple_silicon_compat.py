from __future__ import annotations

import platform
import sys

import pytest
import torch

from velveteen.config import ModelConfig
from velveteen.model import VelveteenLM


@pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="requires a native Apple Silicon macOS runner",
)
def test_pytorch_cpu_forward_and_backward_on_apple_silicon():
    assert torch.__version__ == "2.15.0"

    model = VelveteenLM(
        ModelConfig(vocab_size=280, context_length=8, d_model=32, n_layers=1, n_heads=4)
    ).cpu()
    tokens = torch.tensor([[1, 4, 5, 6]], dtype=torch.long)
    loss = model(tokens).square().mean()
    loss.backward()

    assert torch.isfinite(loss)
    assert any(parameter.grad is not None for parameter in model.parameters())
