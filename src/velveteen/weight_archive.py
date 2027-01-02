"""Reversible local compaction of verified shared layers. Never a peer operation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile
import time

from . import enrollment as en, layer_delta
from .checkpoint_sync import _sync_directory
from .generations import _id
from .model_parallel import FAULT
from .parallel_layers import Stage, weight_bytes
from .parallel_worker import GIB, MIB, Worker, archive_base, checked_config
from .shared_model import POINTER


KEEP = 4
MAX_RECORDS = 64
MAX_PROBES = 512
MAX_LAYERS = 12
MAX_BYTES = 16 * MIB
MAX_PINS = 128
SLICE_SECONDS = .30
LESSON_INTERVAL = 10
RESCAN_SECONDS = 3600


def _stamp(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("unsafe archive file")
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns


def _selection(pipe):
    stamp = _stamp(pipe.path)
    if stamp[2] > 4096:
        raise ValueError("invalid selection")
    saved = json.loads(pipe.path.read_bytes())
    if (saved["body"] != {"tip": pipe.tip}
            or en.signer(saved["signature"], POINTER, saved["body"]) != pipe.owner):
        raise ValueError("unverified local selection")
    return stamp


def _pins(pool):
    """Hints can only exclude files. No peer can choose a local deletion target."""
    pipe = pool.pipe
    keep = set(pipe._seed_digests)
    body = pipe.state
    for _ in range(KEEP):
        keep.update(body["digests"])
        if not body["previous"]:
            break
        body = pipe.journal.read(body["previous"])
    tips = set()
    if pipe.study_guard and pipe.study_guard.baseline_tip:
        tips.add(pipe.study_guard.baseline_tip)
    for (_, anchor), reference in pool.retention.references.items():
        tips.add(anchor)
        if reference.fallback:
            tips.add(reference.fallback[0])
    for row in pool.members().values():
        tips.update(row[k] for k in ("tip", "study_anchor", "_retention", "history_tip")
                    if _id(row.get(k)))
        if len(tips) > MAX_PINS:
            return None
    for tip in tips:
        if tip != pipe.tip:
            keep.update(pipe.journal.read(tip)["digests"])
    return keep


def _write(worker, path, data):
    """The full copy remains authoritative until the new file survives readback."""
    if worker.used + len(data) > worker.disk_budget:
        # Maintenance cannot block the reader by reserving its next step.
        raise ValueError("not enough staging space")
    # Publish only a complete file, exclusively. A short write or a full
    # filesystem must not leave a partial archive at the digest's name.
    with NamedTemporaryFile(dir=path.parent) as stream:
        if stream.write(data) != len(data):
            raise OSError("short archive write")
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)
        worker.used += len(data)


def _pack(pipe, pointer, config, index, digest, base):
    """Caller holds the pipeline lock. Serialize a single replacement with disk I/O."""
    worker, space = pipe.worker, pipe.space
    if archive_base(digest) or not archive_base(base) or weight_bytes(config, index) > worker.budget:
        return
    path = worker._path(space, digest)
    packed = path.with_suffix(".vd1")
    stamp = worker._history_stamp(space, digest)
    base_stamp = worker._history_stamp(space, base)
    if not 0 < stamp[2] == base_stamp[2] <= layer_delta.MAX_BASE:
        return
    raw = worker._full(space, digest, layer_delta.MAX_BASE)
    reference = worker._full(space, base, layer_delta.MAX_BASE)
    Stage(config, index, raw)
    Stage(config, index, reference)
    encoded = layer_delta.pack(reference, raw)
    if encoded is None:
        return
    data = bytes.fromhex(base[7:]) + encoded
    if len(data) >= len(raw):
        return
    with worker.lock:
        if (worker.trials or worker.tapes or worker._history_stamp(space, digest) != stamp
                or worker._history_stamp(space, base) != base_stamp):
            return
        existing = os.path.lexists(packed)
        if not existing:
            _write(worker, packed, data)
        # A crash can leave both representations. Finish only a fully verified
        # pair, never infer success from the name, length, or a peer's receipt.
        saved = _stamp(packed)
        if existing:
            if saved[2] != len(data) or packed.read_bytes() != data:
                raise ValueError("incomplete or conflicting archive")
            with packed.open("rb") as stream:
                os.fsync(stream.fileno())
        _sync_directory(path.parent)
        if (worker._unpack(space, digest) != raw or worker.used < len(raw) + len(data)
                or _stamp(pipe.path) != pointer or _stamp(packed) != saved
                or worker._history_stamp(space, base) != base_stamp
                or worker._history_stamp(space, digest) != stamp):
            raise ValueError("could not verify archived layer")
        path.unlink()
        worker.used -= len(raw)
        saved_bytes = len(raw) - len(data)
        worker._blocked_at = max(0, worker._blocked_at - saved_bytes)
        worker.archive_saved_bytes += saved_bytes
        worker.archive_shards += 1
        _sync_directory(path.parent)


class WeightArchive:
    """Walk backwards from a verified selection, amortizing old stores over heartbeats."""

    def __init__(self):
        self.cursor = self.start = None
        self.index = 0
        self.bases = {}
        self.rescan = 0.
        self.next_lesson = 0.
        self.until = self.overlap = None
        self.deferred = False

    def advance(self, pool, *, after_lesson=False):
        pipe = pool.pipe
        try:
            now = time.monotonic()
            if (pool.stop.is_set() or not pipe.ready or pool.pending or pipe.state["generation"] <= KEEP
                    or pipe.worker.trials or pipe.worker.tapes
                    or (after_lesson and (pool.cancel.is_set() or now < self.next_lesson))
                    or (not self.cursor and self.start == pipe.tip and now < self.rescan)):
                return
            self.next_lesson = now + LESSON_INTERVAL
            deadline = now + SLICE_SECONDS
            pointer = _selection(pipe)
            pins = _pins(pool)
            if pins is None:
                self.deferred = True
                return
            if not self.cursor:
                # Finish the old walk even if the head keeps moving. Later
                # passes need only the new suffix and some shared context.
                self.until = self.overlap
                if time.monotonic() >= self.rescan:
                    self.until = None
                    self.rescan = time.monotonic() + RESCAN_SECONDS
                self.overlap = None
                self.boundary = pipe.state["generation"] - MAX_RECORDS
                self.start = self.cursor = pipe.tip
                self.index = 0
                self.bases.clear()
                self.deferred = False
            remaining, layers, probes = MAX_BYTES, MAX_LAYERS, MAX_PROBES
            for _ in range(MAX_RECORDS):
                body = pipe.journal.read(self.cursor)
                if self.overlap is None and body["generation"] <= self.boundary:
                    self.overlap = self.cursor
                config = checked_config(body["config"])
                while self.index < len(body["digests"]):
                    if (pool.stop.is_set() or pool.pending or not layers or not probes or remaining < layer_delta.MAX_BASE
                            or probes < MAX_PROBES and time.monotonic() >= deadline):
                        return
                    probes -= 1
                    i = self.index
                    self.index += 1
                    digest = body["digests"][i]
                    if digest in pins:
                        continue
                    try:
                        path = pipe.worker._path(pipe.space, digest)
                        if not path.is_file():
                            continue
                        if archive_base(digest):
                            self.bases[i] = digest
                        elif i in self.bases and self.bases[i] not in pins:
                            layers -= 1
                            remaining -= min(path.stat().st_size, layer_delta.MAX_BASE)
                            _pack(pipe, pointer, config, i, digest, self.bases[i])
                    except FAULT:
                        self.deferred = True
                self.cursor, self.index = body["previous"], 0
                if self.cursor is None or self.cursor == self.until:
                    self.cursor = None
                    if self.deferred:
                        self.rescan = min(self.rescan, time.monotonic() + 60)
                    return
        except FAULT:
            self.deferred = True


def restore_full_layers(worker, space):
    """Offline downgrade. Re-create the exact pre-archive layout one layer at a time."""
    count = 0
    with worker.lock:
        for packed in (worker.root / space[7:]).glob("*.vd1"):
            digest = "sha256:" + packed.stem
            path = worker._path(space, digest)
            stamp = _stamp(packed)
            raw = worker._unpack(space, digest)
            worker._store(space, raw, require_full=True)
            full = _stamp(path)
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
            _sync_directory(path.parent)
            if (worker._full(space, digest) != raw or _stamp(path) != full
                    or _stamp(packed) != stamp):
                raise ValueError("could not restore exact layer")
            packed.unlink()
            worker.used -= stamp[2]
            _sync_directory(path.parent)
            count += 1
    return count


def restore_workspace(workspace):
    """Operate only on a stopped desktop workspace. Never start the conductor."""
    import fcntl
    from contextlib import ExitStack

    root = workspace / "parallel" / "shared-v2"
    store = root / "shards"
    if any(p.is_symlink() or not p.is_dir() for p in (workspace, root.parent, root, root / "model", store)):
        raise ValueError("expected an existing desktop workspace")
    with ExitStack() as stack:
        for path in (workspace / "runtime.lock", root / "model" / "training.lock"):
            if path.name == "training.lock" and not os.path.lexists(path):
                continue
            _stamp(path)
            lock = stack.enter_context(path.open("rb"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = root / "resources.json"
        if not settings.exists():
            settings = root / "storage-limit.json"
        if _stamp(settings)[2] > 4096:
            raise ValueError("invalid storage limit")
        limits = json.loads(settings.read_bytes())
        if (settings.name == "resources.json" and isinstance(limits, dict) and set(limits) == {"mib"}
                and type(limits["mib"]) is int and limits["mib"] > 0):
            # Match Pool._restore_limits for pre-v0.1.7 RAM-only settings.
            disk = max(GIB, 2 * limits["mib"] * MIB)
        else:
            disk = limits["disk_bytes"]
        if any(folder.is_symlink() for folder in store.iterdir()):
            raise ValueError("unsafe shard directory")
        worker = Worker(store, MIB, disk_budget=disk)
        restored = 0
        for folder in store.iterdir():
            space = "sha256:" + folder.name
            if folder.is_dir() and _id(space):
                restored += restore_full_layers(worker, space)
        if any(store.glob("*/*.vd1")):
            raise ValueError("unrestored layers remain")
        return restored


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Restore full layers before opening a desktop workspace in older software.")
    parser.add_argument("--restore", type=Path, required=True, metavar="WORKSPACE")
    args = parser.parse_args()
    try:
        print("Restored full layers:", restore_workspace(args.restore))
    except FAULT as exc:
        parser.exit(1, f"Restore incomplete ({type(exc).__name__}). Check locks, integrity and available storage before retrying.\n")
