"""CPU-only sparse residual experts for a frozen Velveteen decoder."""
from __future__ import annotations

import math
from collections.abc import Iterable
from copy import deepcopy
from threading import Event

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelConfig
from .dataset import PreparedDataset
from .federation import _global_l2_norm
from .model import VelveteenLM
from .tokenizer import ByteBPETokenizer
from .training import _batch

MAX_EXPERTS = 8
TOP_K = 2
MAX_NORM = 10.0
BATCH_SIZE = 4
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
EVAL_BATCHES = 4


def template(config: ModelConfig) -> dict[str, Tensor]:
    """Zero reference for one expert. Creating it consumes no random numbers."""
    width = config.d_model
    hidden = min(32, width // 2)
    shapes = dict(up=(hidden, width), up_bias=(hidden,), down=(width, hidden),
                  down_bias=(width,), gate=(1, width), gate_bias=(1,))
    return {name: torch.zeros(shape, dtype=torch.float32) for name, shape in shapes.items()}


class _Expert(nn.Module):
    def __init__(self, config: ModelConfig, tensors: dict[str, Tensor]) -> None:
        super().__init__()
        expected = template(config)
        if set(tensors) != set(expected):
            raise ValueError("unexpected expert tensor names")
        for name, reference in expected.items():
            value = tensors[name]
            if (not isinstance(value, Tensor) or value.device.type != "cpu" or value.layout != torch.strided
                    or value.dtype != reference.dtype or value.shape != reference.shape):
                raise ValueError(f"incompatible expert tensor: {name}")
            self.register_parameter(name, nn.Parameter(value.detach().clone()))
        if _global_l2_norm(self.state_dict()) > MAX_NORM:
            raise ValueError("expert exceeds the norm limit")

    def forward(self, features: Tensor) -> Tensor:
        hidden = F.gelu(F.linear(features, self.up, self.up_bias), approximate="tanh")
        return torch.tanh(F.linear(hidden, self.down, self.down_bias))


class _Mixture(nn.Module):
    def __init__(self, config: ModelConfig, experts: list[dict[str, Tensor]]) -> None:
        super().__init__()
        self.members = nn.ModuleList(_Expert(config, tensors) for tensors in experts)

    def route(self, features: Tensor) -> tuple[Tensor, Tensor]:
        scores = torch.cat([F.linear(features, e.gate, e.gate_bias) for e in self.members], dim=-1)
        # A tie favors the earlier slot in this immutable, ordered snapshot.
        scores, slots = scores.sort(descending=True, stable=True)
        # Include a zero-logit no-op even with just one expert, so its gate gets a gradient.
        selected = scores[:, :TOP_K].clamp(-6, 6)
        weights = F.softmax(F.pad(selected, (0, 1)), dim=-1)
        return slots[:, :TOP_K], weights[:, :-1]

    def forward(self, x: Tensor) -> Tensor:
        tokens = x.flatten(0, 1)
        features = F.layer_norm(tokens, (tokens.shape[-1],))
        slots, weights = self.route(features)
        residual = torch.zeros_like(tokens)
        for slot, member in enumerate(self.members):
            rows, ranks = torch.where(slots == slot)
            if rows.numel():
                # Dispatch only assigned rows. Unselected feed-forward networks never run.
                output = member(features.index_select(0, rows))
                residual.index_add_(0, rows, output * weights[rows, ranks, None])
        # Convex weights and tanh bound each correction to half the token's RMS.
        scale = 0.5 * tokens.square().mean(dim=-1, keepdim=True).sqrt()
        return x + (scale * residual).view_as(x)


def attach(model: VelveteenLM, experts: list[dict[str, Tensor]]) -> VelveteenLM:
    """Return a frozen inference snapshot independent of the model and supplied tensors."""
    if len(experts) > MAX_EXPERTS:
        raise ValueError("too many experts")
    snapshot = deepcopy(model)
    snapshot.experts = _Mixture(model.config, experts) if experts else None
    return snapshot.eval().requires_grad_(False)


def _check_stop(cancel: Event) -> None:
    if cancel.is_set():
        raise InterruptedError("expert training or evaluation stopped")


def _stream(tokenizer: ByteBPETokenizer, documents: Iterable[str], cancel: Event, limit: int) -> Tensor:
    ids = []
    for doc in documents:
        _check_stop(cancel)
        ids.extend(tokenizer.encode(doc, add_bos=True, add_eos=True))
        if len(ids) >= limit:
            break
    _check_stop(cancel)
    return torch.tensor(ids[:limit], dtype=torch.long)


def train_expert(model: VelveteenLM, tokenizer: ByteBPETokenizer, data: PreparedDataset, steps: int,
                 seed: int, cancel: Event, previous: dict[str, Tensor] | None = None) -> dict[str, Tensor]:
    """Fit one gate and bottleneck. Use neither the decoder optimizer nor its sampling stream."""
    _check_stop(cancel)
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("invalid expert training budget")
    if data.train_conversations is not None or data.validation_conversations is not None:
        raise ValueError("expert training requires prepared plain text")
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("expert tokenizer vocabulary differs from the model")
    generator = torch.Generator().manual_seed(seed)
    if previous is None:
        previous = template(model.config)
        previous["up"].normal_(std=0.5 / math.sqrt(model.config.d_model), generator=generator)
        previous["down"].normal_(std=0.005, generator=generator)
    learner = attach(model, [previous])
    member = learner.experts.members[0].requires_grad_(True)
    # Sample complete paragraphs without replacement until we have four times
    # the token budget. Large books need not be fully tokenized for a short round.
    order = torch.randperm(len(data.train_documents), generator=generator).tolist()
    documents = (data.train_documents[i] for i in order)
    stream = _stream(tokenizer, documents, cancel, limit=4 * steps * BATCH_SIZE * model.config.context_length)
    optimizer = torch.optim.AdamW(member.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for _ in range(steps):
        _check_stop(cancel)
        inputs, targets = _batch(stream, BATCH_SIZE, model.config.context_length, generator)
        optimizer.zero_grad(set_to_none=True)
        logits = learner(inputs)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        if not torch.isfinite(loss):
            raise ValueError("non-finite expert training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(member.parameters(), GRAD_CLIP, error_if_nonfinite=True)
        optimizer.step()
        # Keep resumed experts inside the same wire norm budget as new ones.
        norm = _global_l2_norm(member.state_dict())
        if norm > MAX_NORM:
            with torch.no_grad():
                for parameter in member.parameters():
                    parameter.mul_((MAX_NORM - 1e-4) / norm)
    _check_stop(cancel)
    return {name: value.contiguous() for name, value in member.state_dict().items()}


@torch.inference_mode()
def losses(model: VelveteenLM, tokenizer: ByteBPETokenizer, data: PreparedDataset,
           tensors: dict[str, Tensor], cancel: Event) -> dict[str, float]:
    """Report one expert's split prefix scores, separate from the local selection holdouts."""
    _check_stop(cancel)
    candidate = attach(model, [tensors])
    context = model.config.context_length

    def score(documents: list[str]) -> float:
        stream = _stream(tokenizer, documents, cancel, limit=EVAL_BATCHES * context + 1)
        if stream.numel() < 2:
            raise ValueError("expert evaluation needs at least two tokens")
        total = 0.0
        for start in range(0, stream.numel() - 1, context):
            _check_stop(cancel)
            window = stream[start:start + context + 1]
            logits = candidate(window[:-1].unsqueeze(0))[0]
            total += float(F.cross_entropy(logits, window[1:], reduction="sum"))
        _check_stop(cancel)
        if not math.isfinite(total):
            raise ValueError("non-finite expert evaluation loss")
        return total / (stream.numel() - 1)

    train = score(data.train_documents)
    validation = score(data.validation_documents)
    return dict(train_loss=train, validation_loss=validation, perplexity=math.exp(min(validation, 80.0)))
