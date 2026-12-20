from __future__ import annotations

import math
from collections.abc import Iterator
from threading import Event

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        inverse_frequency = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inverse_frequency", inverse_frequency, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[-2]
        positions = torch.arange(length, device=x.device, dtype=self.inverse_frequency.dtype)
        angles = torch.outer(positions, self.inverse_frequency)
        cos = angles.cos().to(dtype=x.dtype).view(1, 1, length, -1)
        sin = angles.sin().to(dtype=x.dtype).view(1, 1, length, -1)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=True)
        self.output = nn.Linear(config.d_model, config.d_model, bias=True)
        self.rope = RotaryEmbedding(self.head_dim, config.rope_base)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.residual_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.rope(q), self.rope(k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal_mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(diagonal=1)
        scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)
        probabilities = self.attention_dropout(torch.softmax(scores, dim=-1))
        values = torch.matmul(probabilities, v).transpose(1, 2).contiguous().view(batch, length, width)
        return self.residual_dropout(self.output(values))


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden = config.d_model * config.ff_multiplier
        self.up = nn.Linear(config.d_model, hidden)
        self.down = nn.Linear(hidden, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down(F.gelu(self.up(x), approximate="tanh")))


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_model)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = nn.LayerNorm(config.d_model)
        self.feed_forward = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.feed_forward_norm(x))


class VelveteenLM(nn.Module):
    """Configurable decoder-only Transformer initialized without external weights."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        # Optional inference snapshot. Dense checkpoints keep their original keys and initialization.
        self.experts: nn.Module | None = None
        self.final_norm = nn.LayerNorm(config.d_model)
        self.apply(self._initialize)
        for block in self.blocks:
            nn.init.normal_(block.attention.output.weight, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))
            nn.init.normal_(block.feed_forward.down.weight, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layers))

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def parameter_count(self, trainable_only: bool = False) -> int:
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if not trainable_only or parameter.requires_grad
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        if token_ids.shape[1] > self.config.context_length:
            raise ValueError("input sequence exceeds configured context_length")
        if token_ids.numel() and (int(token_ids.min()) < 0 or int(token_ids.max()) >= self.config.vocab_size):
            raise ValueError("input contains a token outside the configured vocabulary")
        x = self.embedding_dropout(self.token_embedding(token_ids))
        for block in self.blocks:
            x = block(x)
        if self.experts is not None:
            x = self.experts(x)
        x = self.final_norm(x)
        return F.linear(x, self.token_embedding.weight)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 80,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        eos_id: int | tuple[int, ...] = 258,
    ) -> list[int]:
        return list(prompt_ids) + list(self.generate_tokens(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
            eos_id=eos_id,
        ))

    @torch.inference_mode()
    def generate_tokens(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 80,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float = 1.0,
        generator: torch.Generator | None = None,
        eos_id: int | tuple[int, ...] = 258,
        cancellation_event: Event | None = None,
    ) -> Iterator[int]:
        """Yield generated token IDs as they are sampled, honoring an optional stop event."""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")
        self.eval()
        device = next(self.parameters()).device
        result = list(prompt_ids)
        end_ids = eos_id if isinstance(eos_id, tuple) else (eos_id,)
        for _ in range(max_new_tokens):
            if cancellation_event is not None and cancellation_event.is_set():
                break
            context = result[-self.config.context_length:]
            input_ids = torch.tensor([context], dtype=torch.long, device=device)
            logits = self(input_ids)[0, -1].float() / temperature
            if top_k is not None:
                count = min(top_k, logits.numel())
                threshold = torch.topk(logits, count).values[-1]
                logits = logits.masked_fill(logits < threshold, float("-inf"))
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
                remove = torch.cumsum(sorted_probabilities, dim=-1) - sorted_probabilities > top_p
                sorted_logits[remove] = float("-inf")
                filtered = torch.full_like(logits, float("-inf"))
                logits = filtered.scatter(0, sorted_indices, sorted_logits)
            probabilities = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probabilities, num_samples=1, generator=generator))
            result.append(next_id)
            yield next_id
            if next_id in end_ids:
                break
