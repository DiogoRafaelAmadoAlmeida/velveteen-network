"""One CPU participant in a Velveteen decoder pipeline. No network access here."""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
import math
import os
from pathlib import Path
import stat
import threading
import time
from tempfile import NamedTemporaryFile, TemporaryFile

import torch
from safetensors import SafetensorError
from safetensors.torch import load, save

from . import layer_delta
from .checkpoint import file_sha256
from .checkpoint_sync import _sync_directory
from .config import ModelConfig
from .dataset import sha256_bytes
from .generations import _id
from .parallel_layers import Stage, weight_bytes

MIB = 1024**2
GIB = 1024 * MIB
MAX_PACKET = 64 * MIB
MAX_ACTIVATION = 8 * MIB
MAX_BATCH = 32
MAX_TOKENS = 4096
MAX_TAPE_AGE = 900
MAX_TRIALS = 64


class StorageFull(ValueError):
    """A local shard write would exceed the configured disk allowance."""


class _Trial:
    """One anonymous file per training attempt, never part of the durable store.

    Backward writes decoder blocks from last to first. Promotion consumes them
    in reverse order, so we can truncate the file before writing each durable
    copy. A process exit releases even interrupted or unreachable trials.
    """

    def __init__(self, root):
        self.file = TemporaryFile(dir=root)
        self.blocks = {}
        self.size = 0
        self.touched = time.monotonic()

    def append(self, index, digest, data):
        if index in self.blocks or self.blocks and index >= next(reversed(self.blocks)):
            raise ValueError("invalid candidate block order")
        self.file.seek(self.size)
        try:
            self.file.write(data)
            self.file.flush()
        except OSError:
            self.file.truncate(self.size)
            raise
        self.blocks[index] = (digest, self.size, len(data))
        self.size += len(data)
        self.touched = time.monotonic()

    def read(self, index, digest):
        if index not in self.blocks or self.blocks[index][0] != digest:
            raise ValueError("missing candidate block")
        _, start, size = self.blocks[index]
        self.file.seek(start)
        data = self.file.read(size)
        if len(data) != size or content(data) != digest:
            raise ValueError("candidate hash mismatch")
        self.touched = time.monotonic()
        return data

    def pop(self, index):
        if index != next(reversed(self.blocks)):
            raise ValueError("invalid promotion order")
        _, start, size = self.blocks[index]
        self.file.truncate(start)
        del self.blocks[index]
        self.size = start
        return size


def content(data):
    return "sha256:" + sha256_bytes(data)


def archive_base(digest):
    # Reserve a stable subset of full shards, independent of scan order,
    # generation and restart. A delta can never be another delta's base.
    return digest[7] in "01"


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


def backward_block(candidate, saved, incoming, lr, compute, reading_length=None):
    """Recompute one disposable block from its original, serialized boundary tensors."""
    x = decode(saved, compute).requires_grad_()
    gradient = decode(incoming, compute, x.shape)
    output = candidate(x) if reading_length is None else candidate(x, reading_length=reading_length)
    output.backward(gradient)
    return updated(candidate, lr), encode(x.grad)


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
        self.disk_budget = disk_budget if disk_budget is not None else GIB
        if type(self.disk_budget) is not int or self.disk_budget < 1:
            raise ValueError("invalid shard storage budget")
        self.used = sum(f.lstat().st_size for ext in ("safetensors", "vd1")
                        for f in self.root.glob(f"*/*.{ext}"))
        self.tape_budget = tape_budget
        self.training = allow_training
        self.allowed = None if allowed is None else frozenset(allowed)
        self.cache = OrderedDict()
        self.tapes = {}
        self.trials = {}
        self.reclaimed_bytes = self.reclaimed_shards = 0
        self.reclaimed_history_bytes = self.reclaimed_history_shards = 0
        self.archive_files = sum(1 for _ in self.root.glob("*/*.vd1"))
        self._blocked_at = 0
        self._blocked_trial = None
        self.current_bytes = 0
        self.lock = threading.RLock()

    @property
    def storage_blocked(self):
        with self.lock:
            # Even an otherwise idle worker can outlive a disconnected learner.
            self._purge()
            return self.used >= self.disk_budget or self._blocked_at > self.disk_budget

    def set_disk_budget(self, value, *, restore=False):
        with self.lock:
            if type(value) is not int or value < 1 or not restore and value < self.used:
                raise ValueError("Disk limit must cover the stored weights.")
            if value > self.disk_budget:
                self._blocked_at = 0
            self.disk_budget = value

    def _reserve(self, size, trial=None):
        if self.used + size > self.disk_budget:
            self._blocked_at = self.used + size
            self._blocked_trial = trial
            raise StorageFull("shard storage budget exhausted")

    def _stage(self, owner, step, index, data):
        key = owner, step
        self._reserve(len(data), key)
        if key not in self.trials:
            if len(self.trials) >= MAX_TRIALS:
                raise ValueError("too many pending training attempts")
            self.trials[key] = _Trial(self.root)
        digest = content(data)
        self.trials[key].append(index, digest, data)
        self.used += len(data)
        return digest

    def _discard(self, key):
        trial = self.trials.pop(key, None)
        if trial is not None:
            trial.file.close()
            self.used -= trial.size
            # This attempt would need its own scratch space again on retry.
            # A different reader releasing space, however, can make it fit.
            if self._blocked_at and self._blocked_trial != key:
                self._blocked_at = max(0, self._blocked_at - trial.size)
            self.reclaimed_bytes += trial.size
            self.reclaimed_shards += len(trial.blocks)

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

    def _store(self, owner, data, *, require_full=False):
        digest = content(data)
        path = self._path(owner, digest)
        if path.exists():
            if not path.is_file() or file_sha256(path) != digest[7:]:
                raise ValueError("existing shard is damaged")
            return digest
        if not require_full and path.with_suffix(".vd1").exists():
            # A peer can repair a damaged archive with exact verified bytes.
            try:
                if self.read(owner, digest) == data:
                    return digest
            except (OSError, ValueError):
                pass
        self._reserve(len(data))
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

    def present(self, owner, digest):
        """Presence only. Never issue a receipt without actually reading the layer."""
        path = self._path(owner, digest)
        return path.exists() or os.path.lexists(path.with_suffix(".vd1"))

    def _full(self, owner, digest, maximum=MAX_PACKET):
        path = self._path(owner, digest)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= maximum:
            raise ValueError("missing or oversized shard")
        with path.open("rb") as stream:
            data = stream.read(info.st_size + 1)
        if len(data) != info.st_size or content(data) != digest:
            raise ValueError("shard hash mismatch")
        return data

    def _unpack(self, owner, digest):
        path = self._path(owner, digest).with_suffix(".vd1")
        info = path.lstat()
        if (archive_base(digest) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or not 32 < info.st_size <= layer_delta.MAX_BASE):
            raise ValueError("invalid archived layer")
        with path.open("rb") as stream:
            data = stream.read(info.st_size + 1)
        base = "sha256:" + data[:32].hex()
        if len(data) != info.st_size or not archive_base(base):
            raise ValueError("invalid layer reference")
        try:
            raw = self._full(owner, base, layer_delta.MAX_BASE)
        except FileNotFoundError as exc:
            raise ValueError("missing archive base") from exc
        return layer_delta.restore(raw, data[32:], digest)

    def read(self, owner, digest):
        try:
            return self._full(owner, digest)
        except FileNotFoundError:
            try:
                return self._unpack(owner, digest)
            except FileNotFoundError:
                raise ValueError("missing or oversized shard") from None

    def _history_stamp(self, owner, digest):
        info = self._path(owner, digest).lstat()
        if self.root.is_symlink() or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("unsafe history shard")
        return [info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns]

    def _retire_history(self, owner, files):
        """Only called locally under a verified shared selection. Never a wire operation."""
        with self.lock:
            changed = False
            try:
                for digest, stamp in files.items():
                    if self.archive_files and archive_base(digest):
                        continue
                    path = self._path(owner, digest)
                    if self._history_stamp(owner, digest) != stamp:
                        continue
                    size = len(self.read(owner, digest))
                    if self._history_stamp(owner, digest) != stamp or size > self.used:
                        continue
                    path.unlink()
                    changed = True
                    self.used -= size
                    self._blocked_at = max(0, self._blocked_at - size)
                    self.reclaimed_history_bytes += size
                    self.reclaimed_history_shards += 1
                    for key in list(self.cache):
                        if key[:2] == (owner, digest):
                            self.current_bytes -= self.cache.pop(key)[2]
            finally:
                if changed:
                    _sync_directory(path.parent)

    def remote_bytes(self, owner, digest, data=None):
        """Optional short-lived local exam copy. Never a storage receipt or a worker stage."""
        key = owner, digest, None, None
        with self.lock:
            if key in self.cache:
                raw = self.cache[key][1]
                if content(raw) == digest:
                    self.cache.move_to_end(key)
                    return raw
                self.current_bytes -= self.cache.pop(key)[2]
            if (data is not None and len(data) <= self.budget - self.current_bytes
                    and content(data) == digest):
                # Share the normal resident LRU, without evicting any assignments
                # just to save a download. Disk reads cannot see these entries.
                self.cache[key] = None, data, len(data)
                self.current_bytes += len(data)
                return data
            return None

    def _load(self, owner, digest, config, index):
        path = self._path(owner, digest)
        # A depth increase leaves existing modules and tensor bytes unchanged.
        key = owner, digest, replace(config, n_layers=1), index
        stamp = None
        if path.exists():
            stat = path.stat()
            stamp = stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        if key in self.cache:
            old, layer, n = self.cache.pop(key)
            if stamp is not None and stamp == old:
                self.cache[key] = old, layer, n
                return layer
            self.current_bytes -= n
        n = weight_bytes(config, index)
        if n > self.budget:
            raise ValueError("layer exceeds resident weight budget")
        while self.current_bytes + n > self.budget:
            self.current_bytes -= self.cache.popitem(last=False)[1][2]
        layer = Stage(config, index, self.read(owner, digest))
        # A cache hit for a cold layer must not hide a changed base.
        if stamp is None:
            return layer
        self.current_bytes += n
        self.cache[key] = stamp, layer, n
        return layer

    def _purge(self):
        now = time.monotonic()
        for key in list(self.tapes):
            if now - self.tapes[key][0] > MAX_TAPE_AGE:
                del self.tapes[key]
        for key, trial in list(self.trials.items()):
            if now - trial.touched > MAX_TAPE_AGE:
                self._discard(key)

    def handle(self, agent, op, meta, data=b"", *, reading_length=None):
        if not _id(agent) or self.allowed is not None and agent not in self.allowed:
            raise ValueError("owner is not allowed")
        with self.lock:
            self._purge()
            if op == "capacity":
                return dict(budget=self.budget, training=self.training, resident=self.current_bytes,
                            disk_free=max(0, self.disk_budget - self.used)), b""
            if op == "trim":
                keep = set(meta["keep"])
                remote = set(meta.get("keep_remote", ()))
                for key in list(self.cache):
                    if key[0] == agent and key[1] not in (remote if key[2] is None else keep):
                        self.current_bytes -= self.cache.pop(key)[2]
                return {}, b""
            if op == "forget":
                self._discard((agent, meta["step"]))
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
            trial_step = meta.get("trial")
            if trial_step is not None:
                if not self.training or not _id(trial_step) or op not in ("read", "forward", "promote"):
                    raise ValueError("invalid candidate request")
                trial = self.trials.get((agent, trial_step))
                if trial is None:
                    raise ValueError("unknown training attempt")
                block = trial.read(index, digest)
                if op == "read":
                    return dict(digest=digest), block
                if op == "promote":
                    self.used -= trial.pop(index)
                    return dict(digest=self._store(agent, block)), b""
                if meta.get("step") is not None:
                    raise ValueError("cannot train a candidate")
                layer = Stage(config, index, block)
            elif op == "read":
                return dict(digest=digest), self.read(agent, digest)
            else:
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
            # Only the local reader can supply this keyword. The network packet
            # and the stage's persistent configuration retain their old limits.
            compute = config
            if reading_length is not None:
                if (not step or type(reading_length) is not int or
                        not config.context_length < reading_length <= min(256, 4 * config.context_length)):
                    raise ValueError("invalid local reading context")
                compute = replace(config, context_length=reading_length)
            if op == "forward":
                x = decode(data, compute)
                with torch.no_grad():
                    result = encode(layer(x) if reading_length is None else layer(x, reading_length=reading_length))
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
            # Recompute this block to avoid keeping every intermediate activation alive.
            data, upstream = backward_block(deepcopy(layer), saved, data, meta["lr"], compute, reading_length)
            if meta.get("stage") is True:
                new = self._stage(agent, step, index, data)
                return dict(digest=new, parent=digest, staged=True), upstream
            # An older learner cannot promote scratch files before signing.
            new = self._store(agent, data)
            return dict(digest=new, parent=digest), upstream
