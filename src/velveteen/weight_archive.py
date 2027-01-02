"""Current-only desktop weight storage. No peer can request retirement."""
from __future__ import annotations

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import stat
import time

from . import enrollment as en
from .checkpoint_sync import _sync_directory
from .generations import _id
from .model_parallel import FAULT
from .network_retention import _measure
from .parallel_layers import MAX_HEADER_BYTES, Stage
from .parallel_worker import GIB, MIB, Worker, archive_base
from .shared_history import LOSS_TOLERANCE, rank
from .shared_model import POINTER
from .study_guard import StudyGuard


MAX_FILES = 131072
MAX_REFERENCES = 524288
MAX_RECORDS = 256
MAX_LAYERS = 16
MAX_PINS = 128
SLICE_SECONDS = .30
RESCAN_SECONDS = 3600


def _stamp(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError("unsafe weight file")
    return info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns


def _selection(pipe):
    stamp = _stamp(pipe.path)
    if pipe.root.is_symlink() or stamp[2] > 4096:
        raise ValueError("invalid selection")
    saved = json.loads(pipe.path.read_bytes())
    if (saved["body"] != {"tip": pipe.tip}
            or en.signer(saved["signature"], POINTER, saved["body"]) != pipe.owner):
        raise ValueError("unverified local selection")
    body = pipe.journal.read(pipe.tip)
    if any(body[k] != pipe.state[k] for k in ("digests", "generation", "config", "loss")):
        raise ValueError("local model differs from selection")
    return stamp


def _current(pipe):
    worker = pipe.worker
    baseline = pipe.root / "study-baseline.json"
    return (_stamp(pipe.path), _stamp(pipe.journal._path(pipe.tip)),
            _stamp(baseline) if os.path.lexists(baseline) else None,
            [worker._history_stamp(pipe.space, d) for d in pipe.state["digests"]])


def _verify(pipe):
    """Check the durable replacement independently before releasing previous files."""
    stamps = _current(pipe)
    pointer = _selection(pipe)
    for i, d in enumerate(pipe.state["digests"]):
        Stage(pipe.config, i, pipe.worker._full(pipe.space, d))
    guard = StudyGuard.open(pipe, pipe.journal.evaluation)
    if guard or pipe.study_guard:
        if (not guard or not pipe.study_guard or guard.baseline_tip != pipe.study_guard.baseline_tip
                or guard.limits != pipe.study_guard.limits
                or guard.excess(_measure(pipe, pipe.state), guard.limits)):
            raise ValueError("unverified retention")
    expected = pipe.state["loss"]
    actual = pipe._measure(pipe.state)
    if (expected is None or not math.isfinite(actual) or abs(expected - actual) > LOSS_TOLERANCE
            or pointer != stamps[0] or stamps != _current(pipe)):
        raise ValueError("could not verify current model")
    return stamps


def _pins(pool, members):
    """Active peer selections are live models, even when behind this reader."""
    pipe = pool.pipe
    keep = set(pipe.state["digests"])
    tips = set()
    if pool._progress[0] > pipe.state["generation"]:
        tips.add(pool._progress[1])
    for row in members.values():
        tips.update(row[k] for k in ("tip", "history_tip") if _id(row.get(k)))
        if len(tips) > MAX_PINS:
            raise ValueError("too many active revisions")
    for tip in tips - {pipe.tip}:
        keep.update(pipe.journal.read(tip)["digests"])
    # Do not destroy a partial reference while its independently checked
    # measurement is still being assembled from other holders.
    for (peer, anchor), reference in pool.retention.references.items():
        if reference.cursor != anchor or (peer not in members and reference.expires <= time.monotonic()):
            continue
        if pipe.study_records.read(pipe, anchor) is None:
            keep.update(pipe.journal.read(anchor)["digests"])
    return keep


def _stage(pipe, raw):
    # Old interrupted promotions may have no journal entry. Only accept the
    # exact decoder's typed, bounded Safetensors layout in its own namespace.
    end = int.from_bytes(raw[:8], "little") + 8
    if not 8 < end <= MAX_HEADER_BYTES + 8:
        raise ValueError("invalid old stage")
    meta = json.loads(raw[8:end])["__metadata__"]["velveteen"]
    index = json.loads(meta)["stage"]
    Stage(pipe.config, index, raw)


class WeightCleanup:
    """Snapshot old files, save measurements, then retire only unchanged stages.

    All turns hold the model lock. A restart loses the scan, never the signed
    scores. A fresh selection can advance during the scan. Its own files and
    any newly written files are always excluded from that scan's removals.
    """

    def __init__(self):
        self.walk = self.verified = None
        self.rescan = 0.
        self.deferred = False
        self.freed = self.removed = 0
        self.held = set()

    def _plan(self, pipe, full, before):
        worker = pipe.worker
        folder = worker.root / pipe.space[7:]
        if folder.is_symlink() or worker.root.is_symlink():
            raise ValueError("unsafe shared storage")
        previous = set(pipe.superseded)
        pipe.superseded.clear()
        if full:
            paths = folder.iterdir()
        else:
            paths = (worker._path(pipe.space, d) for tip in previous
                     for d in pipe.journal.read(tip)["digests"])
        files, packed = {}, {}
        unseen, newer = set(), set()
        selected = rank(pipe.tip, pipe.state)
        current = set(pipe.state["digests"])
        for path in paths:
            digest = "sha256:" + path.stem
            if (path.suffix in (".safetensors", ".vd1") and _id(digest)
                    and (digest not in current or path.suffix == ".vd1") and os.path.lexists(path)):
                info = _stamp(path)
                if info[3] > before[3]:
                    # A copy restored after the pointer is eligible only
                    # with positive evidence of a superseded revision.
                    unseen.add(digest)
                (packed if path.suffix == ".vd1" else files)[digest] = info
                if len(files) + len(packed) > MAX_FILES:
                    raise ValueError("weight inventory too large")
            yield None
        if not files and not packed:
            return

        # A layer may occur in multiple revisions, particularly across growth.
        # Complete every applicable score record before retiring any layer.
        proofs = defaultdict(list)
        count = 0
        tips = ("sha256:" + p.stem for p in pipe.journal.root.glob("*.json")) if full else previous
        for tip in tips:
            body = pipe.journal.read(tip)
            affected = [d for d in body["digests"] if d in files or d in packed]
            if rank(tip, body) < selected:
                newer.update(affected)
            else:
                unseen.difference_update(affected)
            if affected and all(worker.present(pipe.space, d) for d in body["digests"]):
                pipe.study_records.preserve(pipe, tip, body)
                path = pipe.study_records._file(tip)
                proof = path, _stamp(path)
                count += len(affected)
                if count > MAX_REFERENCES:
                    raise ValueError("too many shared stage references")
                for d in affected:
                    proofs[d].append(proof)
            yield None
        # The preview's compressed files must go before any possible full
        # base. An interrupted or damaged archive keeps all potential bases.
        for group, ext in ((packed, ".vd1"), (files, ".safetensors")):
            for d, stamp in group.items():
                if d not in newer and d not in unseen:
                    yield d, ext, stamp, proofs[d]

    def _retire(self, pool, task, pins):
        pipe = pool.pipe
        worker = pipe.worker
        digest, ext, stamp, proofs = task
        path = worker._path(pipe.space, digest).with_suffix(ext)
        packed = ext == ".vd1"
        if digest in pins and not (packed and digest in pipe.state["digests"]):
            self.held.add(digest)
            return
        if not os.path.lexists(path):
            return
        if not packed and archive_base(digest) and worker.archive_files:
            self.held.add(digest)
            return
        if _stamp(path) != stamp:
            raise ValueError("replaced history file")
        raw = worker._unpack(pipe.space, digest) if packed else worker._full(pipe.space, digest)
        _stage(pipe, raw)
        with worker.lock, pool.directory:
            if digest in self.touched:
                # This transfer overlapped the inventory. Take a fresh
                # inventory after the peer moves on, even if training stops.
                self.held.add(digest)
                return
            if (pool.pending or worker.trials or worker.tapes or pool.stop.is_set() or self.busy
                    or self.members != pool._members_locked()
                    or stamp != _stamp(path) or self.verified != _current(pipe)
                    or any(_stamp(p) != old for p, old in proofs) or stamp[2] > worker.used):
                raise ValueError("storage changed during maintenance")
            path.unlink()
            if packed:
                worker.archive_files -= 1
            worker.used -= stamp[2]
            worker._blocked_at = max(0, worker._blocked_at - stamp[2])
            self.freed += stamp[2]
            self.removed += 1
            for key in list(worker.cache):
                if key[:2] == (pipe.space, digest):
                    worker.current_bytes -= worker.cache.pop(key)[2]
            _sync_directory(path.parent)

    def advance(self, pool, *, after_lesson=False):
        pipe, worker = pool.pipe, pool.worker
        if (pool.stop.is_set() or not pipe.ready or pool.pending or not pipe.state["generation"]
                or worker.trials or worker.tapes or after_lesson and pool.cancel.is_set()):
            return
        try:
            now = time.monotonic()
            full = now >= self.rescan
            if not self.walk and not full and not pipe.superseded and not self.held:
                return
            # A larger group can place some of this model only on other
            # computers. Materialize at most one missing current stage per
            # heartbeat, never on a training transaction or over budget.
            for i, digest in enumerate(pipe.state["digests"]):
                if not worker._path(pipe.space, digest).exists():
                    if not after_lesson:
                        raw = pipe._read(i, digest, pipe.state["placements"][i])
                        Stage(pipe.config, i, raw)
                        with worker.lock:
                            if worker.used + len(raw) <= worker.disk_budget:
                                worker._store(pipe.space, raw, require_full=True)
                    self.deferred = True
                    return
            self.members = pool.members()
            pins = _pins(pool, self.members)
            if not self.walk:
                full |= bool(self.held - pins) or len(pipe.superseded) == pipe.superseded.maxlen
                if not full and not pipe.superseded:
                    return
                if full:
                    self.held.clear()
                    self.rescan = now + RESCAN_SECONDS
                self.deferred = False
                self.touched = set()
                self.busy = False
                self.walk = self._plan(pipe, full, _selection(pipe))
            layers = 0
            deadline = now + SLICE_SECONDS
            for _ in range(MAX_RECORDS):
                if pool.stop.is_set() or pool.pending or worker.trials or worker.tapes:
                    return
                task = next(self.walk, False)
                if task is False:
                    self.walk = None
                    if self.deferred:
                        self.rescan = min(self.rescan, now + 60)
                    return
                if task:
                    if self.verified != _current(pipe):
                        self.verified = _verify(pipe)
                        # The independent exam can take a full turn. Allow a
                        # batch after it so an advancing head does not limit
                        # retirement to a single layer per accepted lesson.
                        deadline = time.monotonic() + SLICE_SECONDS
                    try:
                        self._retire(pool, task, pins)
                    except FAULT:
                        self.deferred = True
                    layers += 1
                if layers >= MAX_LAYERS or time.monotonic() >= deadline:
                    return
        except FAULT:
            self.deferred = True
            self.walk = None
            self.rescan = 0.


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
