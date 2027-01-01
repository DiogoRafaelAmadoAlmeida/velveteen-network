"""One independently stored and trainable stage of the Velveteen decoder."""
from __future__ import annotations

from array import array
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import load, save
from torch import Tensor, nn
from torch.nn import functional as F

from .checkpoint import read_checkpoint_metadata, verify_checkpoint
from .config import ModelConfig
from .dataset import canonical_json
from .model import DecoderBlock, RotaryEmbedding

MAX_WEIGHT_BYTES = 256 * 1024**2
MAX_HEADER_BYTES = 4096


def stages(config: ModelConfig) -> range:
    """Stage zero owns both uses of the tied vocabulary matrix."""
    if (config.architecture_version != "velveteen-decoder-v1"
            or any(type(value) is not int for value in (config.vocab_size, config.context_length,
                   config.n_layers, config.n_heads, config.d_model, config.ff_multiplier))
            or any(type(value) not in (int, float) or not math.isfinite(value)
                   for value in (config.rope_base, config.dropout))):
        raise ValueError("unsupported decoder configuration")
    return range(config.n_layers + 1)


def _shapes(config: ModelConfig, stage: int) -> dict[str, tuple[int, ...]]:
    """Compute sizes before allocating any tensors, including on planning-only hosts."""
    if type(stage) is not int or stage not in stages(config):
        raise ValueError("invalid decoder stage")
    width = config.d_model
    if not stage:
        return {"token_embedding.weight": (config.vocab_size, width),
                "final_norm.weight": (width,), "final_norm.bias": (width,)}
    hidden = width * config.ff_multiplier
    shapes = {}
    for name, shape in (
        ("attention_norm", (width,)),
        ("attention.qkv", (3 * width, width)),
        ("attention.output", (width, width)),
        ("feed_forward_norm", (width,)),
        ("feed_forward.up", (hidden, width)),
        ("feed_forward.down", (width, hidden)),
    ):
        prefix = f"blocks.{stage - 1}.{name}"
        shapes[prefix + ".weight"] = shape
        shapes[prefix + ".bias"] = shape[:1]
    return shapes


def weight_bytes(config: ModelConfig, stage: int) -> int:
    """Raw float32 parameter bytes, excluding the bounded Safetensors header."""
    return 4 * sum(math.prod(shape) for shape in _shapes(config, stage).values())


def _checked_size(config: ModelConfig, stage: int) -> int:
    size = weight_bytes(config, stage)
    if size > MAX_WEIGHT_BYTES:
        raise ValueError("decoder stage exceeds the local weight limit")
    return size


def _metadata(config: ModelConfig, stage: int) -> dict[str, str]:
    # One metadata field keeps the serialized bytes independent of map iteration order.
    # Depth is signed in the pipeline manifest. A block's own shape and operations
    # do not change when more blocks are appended, so its digest must stay stable.
    architecture = config.to_dict()
    del architecture["n_layers"]
    description = dict(schema=1, stage=stage, model_config=architecture)
    return {"velveteen": canonical_json(description).decode("utf-8")}


def _validate(tensors: dict[str, Tensor], config: ModelConfig, stage: int) -> None:
    shapes = _shapes(config, stage)
    if tensors.keys() != shapes.keys():
        raise ValueError("incorrect decoder stage tensor names")
    for name, tensor in tensors.items():
        if (tensor.dtype != torch.float32 or tensor.device.type != "cpu"
                or tensor.shape != shapes[name] or not torch.isfinite(tensor).all()):
            raise ValueError(f"malformed or non-finite stage tensor: {name}")


def _dump(tensors: dict[str, Tensor], config: ModelConfig, stage: int) -> bytes:
    _validate(tensors, config, stage)
    return save(tensors, metadata=_metadata(config, stage))


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key in stage header")
    return result


def _load(payload: bytes, config: ModelConfig, stage: int) -> dict[str, Tensor]:
    size = _checked_size(config, stage)
    if not isinstance(payload, bytes) or not 8 < len(payload) - size <= MAX_HEADER_BYTES:
        raise ValueError("invalid stage payload size")
    end = int.from_bytes(payload[:8], "little") + 8
    if end != len(payload) - size:
        raise ValueError("invalid stage header size")
    try:
        header = json.loads(payload[8:end], object_pairs_hook=_unique)
        if not isinstance(header, dict) or header.pop("__metadata__", None) != _metadata(config, stage):
            raise ValueError("stage metadata does not match the decoder configuration")
        shapes = _shapes(config, stage)
        if header.keys() != shapes.keys():
            raise ValueError("incorrect decoder stage tensor names")
        for name, shape in shapes.items():
            entry = header[name]
            if (not isinstance(entry, dict) or entry.keys() != {"shape", "dtype", "data_offsets"}
                    or entry["dtype"] != "F32" or entry["shape"] != list(shape)):
                raise ValueError(f"invalid stage tensor layout: {name}")
        # The Safetensors decoder also validates ranges, overlaps and complete data coverage.
        tensors = load(payload)
    except (SafetensorError, OverflowError, RuntimeError, RecursionError, KeyError) as error:
        raise ValueError("malformed stage Safetensors") from error
    _validate(tensors, config, stage)
    return tensors


def initial(config: ModelConfig, stage: int, seed: int) -> bytes:
    """Use the dense initialization rules with an independent RNG for each stage."""
    _checked_size(config, stage)
    if type(seed) is not int:
        raise ValueError("invalid stage seed")
    key = hashlib.sha256(canonical_json(["velveteen-stage-v1", seed, stage])).digest()
    generator = torch.Generator(device="cpu").manual_seed(int.from_bytes(key[:8], "little"))
    tensors = {}
    for name, shape in _shapes(config, stage).items():
        value = torch.empty(shape, device="cpu", dtype=torch.float32)
        if name.endswith(".bias"):
            value.zero_()
        elif len(shape) == 1:
            value.fill_(1)
        else:
            residual = name.endswith(("attention.output.weight", "feed_forward.down.weight"))
            std = 0.02 / math.sqrt(2 * config.n_layers) if residual else 0.02
            value.normal_(std=std, generator=generator)
        tensors[name] = value
    return _dump(tensors, config, stage)


def identity_block(config: ModelConfig, stage: int, seed: int) -> bytes:
    """Append a trainable residual block whose initial function is exactly x -> x."""
    if not stage:
        raise ValueError("the tied embedding cannot be a residual block")
    tensors = _load(initial(config, stage, seed), config, stage)
    for name in ("attention.output", "feed_forward.down"):
        for field in ("weight", "bias"):
            tensors[f"blocks.{stage-1}.{name}.{field}"].zero_()
    return _dump(tensors, config, stage)


def shared_identity_block(config: ModelConfig, stage: int, seed: int) -> bytes:
    """Reproducible residual growth for participants validating the same signed history.

    The uniform samples come from a fixed byte stream. All arithmetic on these
    little-endian 16-bit integers is exact in float32, including the half step
    that centers the distribution. No machine-specific normal sampler is used.
    """
    _checked_size(config, stage)
    if not stage or type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("invalid shared growth stage or seed")
    tensors = {}
    for name, shape in _shapes(config, stage).items():
        if name.endswith((".bias", "attention.output.weight", "feed_forward.down.weight")):
            value = torch.zeros(shape, device="cpu", dtype=torch.float32)
        elif len(shape) == 1:
            value = torch.ones(shape, device="cpu", dtype=torch.float32)
        else:
            key = canonical_json(["velveteen-shared-growth-v1", seed, stage, name])
            samples = array("h", hashlib.shake_256(key).digest(2 * math.prod(shape)))
            if sys.byteorder == "big":
                samples.byteswap()
            value = torch.frombuffer(samples, dtype=torch.int16).float().view(shape)
            value.add_(0.5).mul_(2**-20)
        tensors[name] = value
    return _dump(tensors, config, stage)


class Stage(nn.Module):
    """Preserve dense parameter names and a single trainable tied embedding."""

    # An inference-time cache fill must remain usable for a later training step.
    @torch.inference_mode(False)
    def __init__(self, config: ModelConfig, stage: int, payload: bytes) -> None:
        super().__init__()
        tensors = _load(payload, config, stage)
        self.config = config
        self.stage = stage
        # Construct only local module structure. assign=True installs the decoded
        # parameters directly, without randomizing a second set of weights.
        with torch.device("meta"):
            if stage == 0:
                self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
                self.embedding_dropout = nn.Dropout(config.dropout)
                self.final_norm = nn.LayerNorm(config.d_model)
            else:
                self.blocks = nn.ModuleDict({str(stage - 1): DecoderBlock(config)})
        if stage:
            # RoPE is a derived, non-persistent buffer absent from the checkpoint.
            with torch.device("cpu"):
                self.blocks[str(stage - 1)].attention.rope = RotaryEmbedding(
                    config.d_model // config.n_heads, config.rope_base)
        self.load_state_dict(tensors, strict=True, assign=True)
        self.eval()

    def dump(self) -> bytes:
        return _dump(self.state_dict(), self.config, self.stage)

    def embed(self, ids: Tensor) -> Tensor:
        if self.stage != 0:
            raise ValueError("only stage zero can embed tokens")
        if (ids.ndim != 2 or not ids.shape[0] or not 1 <= ids.shape[1] <= self.config.context_length
                or ids.device.type != "cpu" or ids.dtype not in (torch.int32, torch.int64)
                or ids.min() < 0 or ids.max() >= self.config.vocab_size):
            raise ValueError("invalid stage token IDs")
        return self.embedding_dropout(self.token_embedding(ids))

    def _check_hidden(self, hidden: Tensor, width=None) -> None:
        if (hidden.ndim != 3 or not hidden.shape[0] or not 1 <= hidden.shape[1] <= (width or self.config.context_length)
                or hidden.shape[2] != self.config.d_model or hidden.dtype != torch.float32
                or hidden.device.type != "cpu" or not torch.isfinite(hidden).all()):
            raise ValueError("invalid decoder hidden states")

    def project(self, hidden: Tensor) -> Tensor:
        if self.stage != 0:
            raise ValueError("only stage zero can project logits")
        self._check_hidden(hidden)
        return F.linear(self.final_norm(hidden), self.token_embedding.weight)

    def forward(self, hidden: Tensor, *, reading_length=None) -> Tensor:
        if self.stage == 0:
            raise ValueError("use embed or project on stage zero")
        if reading_length is not None and not self.config.context_length < reading_length <= min(
                256, 4 * self.config.context_length):
            raise ValueError("invalid reading context")
        self._check_hidden(hidden, reading_length)
        return self.blocks[str(self.stage - 1)](hidden)


class CheckpointSource:
    """Verify one immutable checkpoint once, then read one stage per request.

    Artifact hashes are streamed, including the optimizer and runtime. Only
    model tensors from the requested stage are ever materialized.
    """

    def __init__(self, run: Path) -> None:
        self._reader: safe_open | None = None
        path, metadata = read_checkpoint_metadata(run)
        self.path = path.resolve()
        self._model = self.path / "model.safetensors"
        self._stamp = self._file_stamp()
        verify_checkpoint(self.path, metadata)
        try:
            self.config = ModelConfig.from_dict(metadata["model_config"])
            if self.config.to_dict() != metadata["model_config"]:
                raise ValueError("incomplete checkpoint model configuration")
            self.tokenizer_id = metadata["tokenizer_id"]
            self.checkpoint_id = metadata["checkpoint_id"]
            self.weight_sha256 = metadata["files"]["model.safetensors"]
        except (KeyError, TypeError, OverflowError) as error:
            raise ValueError("invalid checkpoint metadata") from error
        if not isinstance(self.tokenizer_id, str) or not self.tokenizer_id:
            raise ValueError("invalid checkpoint tokenizer ID")
        size = _checked_size(self.config, 0) + self.config.n_layers * _checked_size(self.config, 1)
        if not 8 < self._model.stat().st_size - size <= MAX_HEADER_BYTES * (self.config.n_layers + 1):
            raise ValueError("checkpoint model size does not match architecture")

    def _file_stamp(self) -> tuple[int, ...]:
        info = self._model.stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    def _unchanged(self) -> None:
        if self._file_stamp() != self._stamp:
            raise ValueError("checkpoint model changed during extraction")

    def __enter__(self) -> CheckpointSource:
        if self._reader is not None:
            raise ValueError("checkpoint source already open")
        self._unchanged()
        with ExitStack() as files:
            try:
                reader = files.enter_context(safe_open(self._model, framework="pt", device="cpu", backend="pread"))
            except SafetensorError as error:
                raise ValueError("invalid checkpoint Safetensors") from error
            names = set(reader.keys())
            for stage in stages(self.config):
                for name, shape in _shapes(self.config, stage).items():
                    if name not in names:
                        raise ValueError(f"missing checkpoint tensor: {name}")
                    names.remove(name)
                    view = reader.get_slice(name)
                    if view.get_dtype() != "F32" or tuple(view.get_shape()) != shape:
                        raise ValueError(f"invalid checkpoint tensor layout: {name}")
            if names:
                raise ValueError("unexpected checkpoint tensor names")
            self._unchanged()
            self._files = files.pop_all()
            self._reader = reader
            return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._reader = None
        self._files.close()

    def extract(self, stage: int) -> bytes:
        if self._reader is None:
            raise ValueError("checkpoint source is not open")
        self._unchanged()
        tensors = {name: self._reader.get_tensor(name) for name in _shapes(self.config, stage)}
        self._unchanged()
        return _dump(tensors, self.config, stage)


def extract(run: Path, stage: int) -> bytes:
    """For multiple stages reuse a single open CheckpointSource."""
    with CheckpointSource(run) as source:
        return source.extract(stage)
