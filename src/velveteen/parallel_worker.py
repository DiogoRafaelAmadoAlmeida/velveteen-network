"""One CPU participant in a Velveteen decoder pipeline. No network access here."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
import math
import os
from pathlib import Path
import threading
import time
from tempfile import NamedTemporaryFile

import torch
from safetensors import SafetensorError
from safetensors.torch import load, save

from .checkpoint import file_sha256
from .checkpoint_sync import _sync_directory
from .config import ModelConfig
from .dataset import sha256_bytes
from .generations import _id
from .parallel_layers import Stage, weight_bytes

MIB = 1024**2
MAX_PACKET = 64 * MIB
MAX_ACTIVATION = 8 * MIB
MAX_BATCH = 32
MAX_TOKENS = 4096
MAX_TAPE_AGE = 900


def content(data):
    return "sha256:" + sha256_bytes(data)


def checked_config(raw):
    config = ModelConfig.from_dict(raw)
    if (config.to_dict() != raw or config.architecture_version != "velveteen-decoder-v1"
            or any(type(getattr(config, k)) is not int for k in
                   ("d_model", "n_heads", "n_layers", "ff_multiplier", "vocab_size", "context_length"))
            or not math.isfinite(config.rope_base) or config.dropout != 0
            or config.context_length > MAX_TOKENS or config.n_layers > 4096):
        raise ValueError("unsupported pipeline configuration (requires dropout 0)")
    return config


def encode(value):
    return save({"x": value.detach().contiguous()})


def decode(payload, config, shape=None):
    if not 0 < len(payload) <= MAX_ACTIVATION + 1024:
        raise ValueError("activation exceeds transfer limit")
    try:
        tensors = load(payload)
    except (SafetensorError, RuntimeError, OverflowError) as exc:
        raise ValueError("malformed tensor packet") from exc
    if set(tensors) != {"x"}:
        raise ValueError("expected one activation")
    x = tensors["x"]
    if (x.ndim != 3 or x.dtype != torch.float32 or not 1 <= x.size(0) <= MAX_BATCH
            or not 1 <= x.size(1) <= config.context_length or x.size(2) != config.d_model
            or x.size(0)*x.size(1) > MAX_TOKENS or (shape is not None and x.shape != shape)
            or x.size(0)*x.size(1)**2*config.n_heads > 8 * MIB
            or x.numel()*config.ff_multiplier > 8 * MIB
            or not torch.isfinite(x).all() or x.abs().max() > 1e6):
        raise ValueError("invalid or oversized activation")
    return x


def updated(stage, lr):
    """Make an immutable candidate. A failed operation cannot mutate the serving copy."""
    if type(lr) not in (int, float) or not 0 < lr <= 1:
        raise ValueError("invalid learning rate")
    with torch.no_grad():
        for parameter in stage.parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise ValueError("invalid gradient")
            parameter.add_(parameter.grad, alpha=-lr)
            if not torch.isfinite(parameter).all() or parameter.abs().max() > 1e4:
                raise ValueError("invalid candidate")
    return stage.dump()


class Worker:
    """A participant's own bounded weight cache, immutable disk store and short-lived inputs.

    The transport supplies the authenticated owner. No message can choose another owner's
    paths. Disk history is never reclaimed implicitly. The resident weight quota excludes
    the CPU runtime, temporary transfer buffers, one working layer and activation memory.
    """

    def __init__(self, root: Path, budget: int, *, allow_training=False, disk_budget=None,
                 allowed=None, tape_budget=32*MIB):
        if type(budget) is not int or budget < 1:
            raise ValueError("invalid resident weight budget")
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ValueError("invalid worker store")
        self.budget = budget
        self.disk_budget = disk_budget if disk_budget is not None else max(64*MIB, 16*budget)
        self.used = sum(f.stat().st_size for f in self.root.glob("*/*.safetensors"))
        self.tape_budget = tape_budget
        self.training = allow_training
        self.allowed = None if allowed is None else frozenset(allowed)
        self.cache = OrderedDict()
        self.tapes = {}
        self.current_bytes = 0
        self.lock = threading.RLock()

    def _path(self, owner, digest):
        if not _id(owner) or not _id(digest):
            raise ValueError("invalid identity or shard digest")
        folder = self.root / owner[7:]
        if folder.is_symlink():
            raise ValueError("unsafe owner directory")
        path = folder / (digest[7:] + ".safetensors")
        if path.is_symlink():
            raise ValueError("unsafe shard")
        return path

    def _store(self, owner, data):
        digest = content(data)
        path = self._path(owner, digest)
        if path.exists():
            if not path.is_file() or file_sha256(path) != digest[7:]:
                raise ValueError("existing shard is damaged")
            return digest
        if self.used + len(data) > self.disk_budget:
            raise ValueError("shard storage budget exhausted")
        path.parent.mkdir(mode=0o700, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            try:
                out.write(data)
                out.flush()
                os.fsync(out.fileno())
                os.link(out.name, path)
                self.used += len(data)
            finally:
                Path(out.name).unlink(missing_ok=True)
        _sync_directory(path.parent)
        return digest

    def read(self, owner, digest):
        path = self._path(owner, digest)
        if not path.is_file() or not 0 < path.stat().st_size <= MAX_PACKET:
            raise ValueError("missing or oversized shard")
        data = path.read_bytes()
        if content(data) != digest:
            raise ValueError("shard hash mismatch")
        return data

    def _load(self, owner, digest, config, index):
        path = self._path(owner, digest)
        stat = path.stat()
        # A depth increase leaves existing modules and tensor bytes unchanged.
        key = owner, digest, replace(config, n_layers=1), index
        stamp = stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        if key in self.cache:
            old, layer, n = self.cache.pop(key)
            if stamp == old:
                self.cache[key] = old, layer, n
                return layer
            self.current_bytes -= n
        n = weight_bytes(config, index)
        if n > self.budget:
            raise ValueError("layer exceeds resident weight budget")
        while self.current_bytes + n > self.budget:
            self.current_bytes -= self.cache.popitem(last=False)[1][2]
        layer = Stage(config, index, self.read(owner, digest))
        self.current_bytes += n
        self.cache[key] = stamp, layer, n
        return layer

    def _purge(self):
        now = time.monotonic()
        for key in list(self.tapes):
            if now - self.tapes[key][0] > MAX_TAPE_AGE:
                del self.tapes[key]

    def handle(self, agent, op, meta, data=b""):
        if not _id(agent) or self.allowed is not None and agent not in self.allowed:
            raise ValueError("owner is not allowed")
        with self.lock:
            self._purge()
            if op == "capacity":
                return dict(budget=self.budget, training=self.training, resident=self.current_bytes,
                            disk_free=max(0, self.disk_budget - self.used)), b""
            if op == "trim":
                keep = set(meta["keep"])
                for key in list(self.cache):
                    if key[0] == agent and key[1] not in keep:
                        self.current_bytes -= self.cache.pop(key)[2]
                return {}, b""
            if op == "forget":
                for key in list(self.tapes):
                    if key[:2] == (agent, meta["step"]):
                        del self.tapes[key]
                return {}, b""
            index, digest = meta["index"], meta["digest"]
            config = checked_config(meta["config"])
            if type(index) is not int or not 0 <= index <= config.n_layers or not _id(digest):
                raise ValueError("invalid stage")
            size = weight_bytes(config, index)
            if size > self.budget or size + 4096 > MAX_PACKET:
                raise ValueError("stage exceeds weight or transport budget")
            if op == "read":
                return dict(digest=digest), self.read(agent, digest)
            if op == "put":
                if not size <= len(data) <= size+4096 or content(data) != digest:
                    raise ValueError("invalid stage bytes")
                Stage(config, index, data)
                self._store(agent, data)
            layer = self._load(agent, digest, config, index)
            if op in ("put", "check"):
                return dict(digest=digest), b""
            if index == 0:
                raise ValueError("embedding and projection are local to the session")
            step = meta.get("step")
            if step is not None and (not self.training or not _id(step)):
                raise ValueError("training requires worker consent and a step ID")
            key = agent, step, digest, index
            if op == "forward":
                x = decode(data, config)
                with torch.no_grad():
                    result = encode(layer(x))
                if step:
                    if key in self.tapes:
                        raise ValueError("duplicate forward pass")
                    if sum(len(s[1]) for s in self.tapes.values()) + len(data) > self.tape_budget:
                        raise ValueError("activation budget exhausted")
                    self.tapes[key] = time.monotonic(), data
                return dict(digest=digest), result
            if op != "backward" or not step or key not in self.tapes:
                raise ValueError("no matching forward pass")
            _, saved = self.tapes.pop(key)
            x = decode(saved, config).requires_grad_()
            gradient = decode(data, config, x.shape)
            # Recompute this block to avoid keeping every intermediate activation alive.
            candidate = deepcopy(layer)
            candidate(x).backward(gradient)
            new = self._store(agent, updated(candidate, meta["lr"]))
            return dict(digest=new, parent=digest), encode(x.grad)
