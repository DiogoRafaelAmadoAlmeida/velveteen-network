from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 512
    context_length: int = 64
    d_model: int = 160
    n_layers: int = 4
    n_heads: int = 4
    ff_multiplier: int = 4
    dropout: float = 0.0
    rope_base: float = 10_000.0
    architecture_version: str = "velveteen-decoder-v1"

    def __post_init__(self) -> None:
        if self.vocab_size < 260:
            raise ValueError("vocab_size must include 256 bytes and four reserved tokens")
        if self.context_length < 2:
            raise ValueError("context_length must be at least 2")
        if self.n_heads < 1:
            raise ValueError("n_heads must be >= 1")
        if self.d_model < 8 or self.d_model % self.n_heads:
            raise ValueError("d_model must be >= 8 and divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("per-head dimension must be even for rotary embeddings")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.ff_multiplier < 1:
            raise ValueError("ff_multiplier must be >= 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.rope_base <= 0:
            raise ValueError("rope_base must be positive")

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ModelConfig":
        return cls(**data)  # type: ignore[arg-type]


@dataclass(frozen=True)
class TrainingConfig:
    steps: int = 20
    batch_size: int = 4
    gradient_accumulation: int = 1
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 2
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_interval: int = 10
    eval_batches: int = 4
    checkpoint_interval: int = 10
    seed: int = 17
    num_threads: int = 2

    def __post_init__(self) -> None:
        for field in ("steps", "batch_size", "gradient_accumulation", "eval_interval",
                      "eval_batches", "checkpoint_interval", "num_threads"):
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be >= 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if self.weight_decay < 0 or self.grad_clip <= 0:
            raise ValueError("weight_decay must be non-negative and grad_clip positive")

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)
