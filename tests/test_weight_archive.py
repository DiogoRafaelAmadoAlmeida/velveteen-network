"""Disposable signed lineages, including weights written by pre-archive workers."""
import json
from pathlib import Path
import shutil

import pytest

from test_parallel_pool import CHAT, online, restart, sessions
from velveteen import weight_archive as archive
from velveteen.network_retention import _measure
from velveteen.parallel_worker import StorageFull, Worker, archive_base, content
from velveteen.study_guard import StudyGuard


def inventory(pool):
    return {"sha256:" + p.stem: p.read_bytes() for p in pool.worker.root.glob("*/*.safetensors")}


def accumulate(a, tmp_path, count=24):
    # Model a store from a previous installation with no solo receipts.
    from velveteen.parallel_learning import train
    revisions = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(a.pipe, "_compact", lambda state: None)
        train(a.pipe, a.identity, a.evaluation, dataset=tmp_path / "lesson", steps=count,
              start_offset=0, lr=.001, cancel=a.cancel, report=lambda _: None)
    a._snapshot()
    tip = a.pipe.tip
    while tip != a.pipe.space:
        revisions.append(tip)
        tip = a.pipe.journal.read(tip)["previous"]
    revisions.reverse()
    assert len(revisions) == count
    return revisions


def test_legacy_replicas_shrink_without_changing_one_byte_or_score(sessions, tmp_path):
    a, _, late = sessions
    revisions = accumulate(a, tmp_path)
    guard = StudyGuard.open(a.pipe, a.pipe.journal.evaluation, enable=True)
    a.pipe.study_guard = guard
    baseline = (a.pipe.root / "study-baseline.json").read_bytes()
    records = {p.name: p.read_bytes() for p in a.pipe.journal.root.glob("*.json")}
    scores = _measure(a.pipe, a.pipe.state)
    a.worker._store(a.pipe.space, b"unknown")
    old = inventory(a)
    before = a.worker.used
    reply = a.post("/api/chat", CHAT)
    a.close()
    a = restart(a)
    assert old == inventory(a) and not a.worker.archive_shards
    # Keep placement unchanged while comparing exact savings and chat.
    # A second holder would also initiate an independent growth record.
    online(a)
    for _ in range(12):
        a.refresh(a.wire.refresh())
    assert a.worker.used < before
    assert a.status()["archive_saved_bytes"] == before - a.worker.used
    assert 0 < a.status()["archive_shards"] == len(old) - len(inventory(a))
    assert not ({"archive_shards", "archive_saved_bytes", "archive_deferred"} & a._hello().keys())
    assert a.worker._path(a.pipe.space, content(b"unknown")).is_file()
    raw = set(inventory(a))
    for tip in [a.pipe.space, *revisions[-archive.KEEP:]]:
        assert set(a.pipe.journal.read(tip)["digests"]) <= raw
    assert {p.name: p.read_bytes() for p in a.pipe.journal.root.glob("*.json")} == records
    assert (a.pipe.root / "study-baseline.json").read_bytes() == baseline
    assert _measure(a.pipe, a.pipe.state) == scores
    assert a.post("/api/chat", CHAT) == reply
    for digest, raw in old.items():
        assert a.worker.read(a.pipe.space, digest) == raw
    a.close()
    restored = restart(a)
    try:
        assert restored.worker.used == a.worker.used
        assert restored.pipe.tip == revisions[-1]
        for digest, raw in old.items():
            assert restored.worker.read(restored.pipe.space, digest) == raw
        online(restored, late)
        assert late.pipe.tip == restored.pipe.tip
        assert restored.pipe.study_guard.limits == scores
        assert _measure(restored.pipe, restored.pipe.state) == scores
        # A returning peer can ask for a historical layer over the unchanged
        # protocol, including storage checks and a delta-unaware read.
        cold = next(d for d in old if not restored.worker._path(restored.pipe.space, d).exists())
        historical = next(body for body in map(restored.pipe.journal.read, revisions)
                          if cold in body["digests"])
        index = historical["digests"].index(cold)
        query = dict(late.pipe._meta(index, cold), report_missing=True)
        for op in ("check", "stored", "read"):
            ack, payload = late.call(restored.pipe.owner, op, query)
            assert ack["digest"] == cold
            if op == "read":
                assert payload == old[cold]
        assert len(_measure(restored.pipe, historical)) == 7
        assert restored.worker._store(restored.pipe.space, old[cold]) == cold
        assert not restored.worker._path(restored.pipe.space, cold).exists()
    finally:
        restored.close()


def test_real_distributed_updates_and_archive_replay(sessions, tmp_path):
    a, b, c = sessions
    online(a, b)
    old = {}
    for i in range(16):
        assert a.train_once(tmp_path / "lesson", lr=.001, start=i % 4)["accepted"]
        b.refresh(b.wire.refresh())
        assert a.pipe.tip == b.pipe.tip
        old.update(inventory(a))
        old.update(inventory(b))
    online(a, b, c)
    # A third participant causes growth. Publish that selection to all peers.
    for p in sessions:
        p.refresh(p.wire.refresh())
    assert all(p.status()["synced"] for p in sessions)
    assert a.worker.archive_shards + b.worker.archive_shards > 0
    for digest, raw in old.items():
        assert any(p.worker.present(p.pipe.space, digest)
                   and p.worker.read(p.pipe.space, digest) == raw for p in (a, b))
    assert c.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    online(a, b, c)
    assert all(p.pipe.tip == c.pipe.tip and p.status()["synced"] for p in sessions)


def pair(pool, tmp_path):
    """Two genuine layers that can be stored in a single-hop delta."""
    tips = accumulate(pool, tmp_path, 12)
    bases = {}
    for t in reversed(tips[:-archive.KEEP]):
        for i, d in enumerate(pool.pipe.journal.read(t)["digests"]):
            if archive_base(d):
                bases[i] = d
            elif i in bases:
                return i, d, bases[i]
    pytest.fail("fixture lacks an eligible historical pair")


def used(worker):
    return sum(f.stat().st_size for f in worker.root.glob("*/*")
               if f.suffix in (".safetensors", ".vd1") and not f.is_symlink())


@pytest.mark.parametrize("event", ["head", "source", "base", "link", "quota", "pending", "trial"])
def test_no_unsafe_conversion(sessions, tmp_path, event):
    a, _, _ = sessions
    i, digest, base = pair(a, tmp_path)
    p, w = a.pipe, a.worker
    src = w._path(p.space, digest)
    anchor = w._path(p.space, base)
    if event == "head":
        saved = json.loads(p.path.read_bytes())
        saved["signature"] = "0" * 192
        p.path.write_text(json.dumps(saved))
    elif event in ("source", "base"):
        damaged = src if event == "source" else anchor
        damaged.write_bytes(b"X" * damaged.stat().st_size)
    elif event == "link":
        (tmp_path / "linked").hardlink_to(src)
    elif event == "quota":
        w.set_disk_budget(w.used)
    elif event == "pending":
        a.pending[p.owner] = p.tip
    elif event == "trial":
        w._stage(p.space, p.tip, i, src.read_bytes())
    before = src.read_bytes()
    a.archive.advance(a)
    assert src.read_bytes() == before and not src.with_suffix(".vd1").exists()
    if event == "trial":
        assert w.trials[p.space, p.tip].read(i, digest) == before
        w._discard((p.space, p.tip))
    assert w.used == used(w)


@pytest.mark.parametrize("event", ["unlink", "fsync", "replaced", "readback"])
def test_interrupted_conversion_keeps_full_copy_and_retries(sessions, tmp_path, monkeypatch, event):
    a, _, _ = sessions
    p, w = a.pipe, a.worker
    i, d, base = pair(a, tmp_path)
    pointer = archive._selection(p)
    path = w._path(p.space, d)
    raw = path.read_bytes()
    before = w.used
    def interrupt(*args):
        raise OSError("interrupted")
    def replace(*args):
        other = path.with_suffix(".new")
        other.write_bytes(raw)
        other.replace(path)
    with monkeypatch.context() as patch:
        if event == "unlink":
            patch.setattr(Path, "unlink", interrupt)
        elif event == "readback":
            patch.setattr(w, "_unpack", lambda *_: b"incorrect")
        else:
            patch.setattr(archive, "_sync_directory", replace if event == "replaced" else interrupt)
        with pytest.raises(OSError if event in ("unlink", "fsync") else ValueError):
            archive._pack(p, pointer, p.config, i, d, base)
    assert path.read_bytes() == raw and w.used == used(w) > before
    assert not w.archive_saved_bytes
    a.close()
    p = restart(a).pipe
    w = p.worker
    archive._pack(p, archive._selection(p), p.config, i, d, base)
    assert w.used == used(w) < before
    assert w.read(p.space, d) == raw and not path.exists()
    assert w.archive_saved_bytes == before - w.used


def test_failed_staging_publishes_nothing_and_training_can_continue(sessions, tmp_path, monkeypatch):
    a, _, _ = sessions
    p, w = a.pipe, a.worker
    i, d, base = pair(a, tmp_path)
    originals = inventory(a)
    before = w.used

    def full(*_):
        raise OSError("no space left")

    with monkeypatch.context() as patch:
        patch.setattr(archive.os, "link", full)
        a.archive.advance(a)
        assert a.archive.deferred and not w.storage_blocked
        assert inventory(a) == originals and w.used == used(w) == before
        assert not list(w.root.glob("*/*.vd1"))
    archive._pack(p, archive._selection(p), p.config, i, d, base)
    assert not w._path(p.space, d).exists()
    assert p._base_bytes(d, archive.layer_delta.MAX_BASE) == originals[d]
    assert p._base_bytes(d, 1) is None
    online(a)
    for offset in range(3):
        assert a.train_once(tmp_path / "lesson", lr=.001, start=offset)["accepted"]
    assert w.reclaimed_history_shards > 0
    assert all(w.read(p.space, digest) == raw for digest, raw in originals.items())
    assert w.used == used(w)


@pytest.mark.parametrize("damage", ["base", "trailing", "cycle", "symlink"])
def test_broken_archive_never_serves_or_acknowledges_bad_bytes(sessions, tmp_path, damage):
    a, b, _ = sessions
    p, w = a.pipe, a.worker
    i, d, base = pair(a, tmp_path)
    path = w._path(p.space, d)
    packed = path.with_suffix(".vd1")
    raw = path.read_bytes()
    archive._pack(p, archive._selection(p), p.config, i, d, base)
    assert w.read(p.space, d) == raw and not path.exists()
    query = p._meta(i, d)
    p.serve(b.pipe.owner, "check", query, b"")
    if damage == "base":
        w._path(p.space, base).write_bytes(b"damaged")
    elif damage == "trailing":
        packed.write_bytes(packed.read_bytes() + b"x")
    elif damage == "cycle":
        packed.write_bytes(bytes.fromhex(d[7:]) + packed.read_bytes()[32:])
    else:
        packed.rename(tmp_path / "other-file")
        packed.symlink_to(tmp_path / "other-file")
    for op in ("read", "stored", "check"):
        with pytest.raises(ValueError):
            p.serve(b.pipe.owner, op, query, b"")
    # An independently valid full repair can still be stored without
    # trusting, overwriting or executing the damaged archive.
    p.serve(b.pipe.owner, "backup", query, raw)
    assert w.read(p.space, d) == raw


def test_offline_expansion_for_older_software_preserves_every_layer(sessions, tmp_path):
    from velveteen.learning_control import exclusive

    a, _, _ = sessions
    accumulate(a, tmp_path)
    old = inventory(a)
    for _ in range(10):
        a.archive.advance(a)
    assert a.worker.archive_shards > 0
    workspace = tmp_path / "offline"
    store = workspace / "parallel" / "shared-v2"
    (store / "model").mkdir(parents=True)
    shutil.copytree(a.worker.root, store / "shards")
    (workspace / "runtime.lock").touch()
    settings = store / "storage-limit.json"
    settings.write_text(json.dumps({"disk_bytes": a.worker.used}))
    with exclusive(workspace / "runtime.lock"), pytest.raises(BlockingIOError):
        archive.restore_workspace(workspace)
    with exclusive(store / "model/training.lock"), pytest.raises(BlockingIOError):
        archive.restore_workspace(workspace)
    with pytest.raises(StorageFull):
        archive.restore_workspace(workspace)
    settings.write_text(json.dumps({"disk_bytes": a.worker.disk_budget}))
    link = store / "shards" / "untrusted"
    link.symlink_to(a.worker.root, target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe shard directory"):
        archive.restore_workspace(workspace)
    link.unlink()
    assert archive.restore_workspace(workspace) == a.worker.archive_shards
    assert archive.restore_workspace(workspace) == 0
    w = Worker(store / "shards", a.worker.budget)
    assert not list(w.root.glob("*/*.vd1"))
    assert w.used == sum(map(len, old.values()))
    assert all(w._path(a.pipe.space, d).read_bytes() == raw for d, raw in old.items())


def test_heartbeat_protects_baselines_and_resumes_bounded_work(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    tips = accumulate(a, tmp_path)
    a.pipe.study_guard = StudyGuard.open(a.pipe, a.pipe.journal.evaluation, enable=True)
    before = inventory(a)
    peer_anchor, peer_tip = tips[3], tips[9]
    row = dict(b._hello(), tip=peer_tip, study_anchor=peer_anchor)
    a._remember(b.pipe.owner, row)
    monkeypatch.setattr(archive, "MAX_LAYERS", 1)
    a.archive.advance(a)
    assert a.archive.cursor and a.worker.archive_shards <= 1
    for _ in range(150):
        n = a.worker.archive_shards
        a.archive.advance(a)
        assert a.worker.archive_shards <= n + 1
        if not a.archive.cursor:
            break
    assert not a.archive.cursor and a.worker.archive_shards > 1
    for tip in (peer_anchor, peer_tip, a.pipe.study_guard.baseline_tip):
        for digest in a.pipe.journal.read(tip)["digests"]:
            assert a.worker._path(a.pipe.space, digest).read_bytes() == before[digest]
    with pytest.raises(ValueError, match="unknown shared operation"):
        a.pipe.serve(b.pipe.owner, "archive", {"digest": next(iter(before))}, b"")
    assert all(a.worker.read(a.pipe.space, d) == raw for d, raw in before.items())


def test_busy_reader_can_compact_between_lessons_without_a_heartbeat(sessions, tmp_path, monkeypatch):
    from velveteen import parallel_pool

    a, _, _ = sessions
    accumulate(a, tmp_path)
    old = inventory(a)
    monkeypatch.setattr(archive, "MAX_LAYERS", 1)
    monkeypatch.setattr(archive, "SLICE_SECONDS", 60)

    def learn(*args, report, **kwargs):
        for _ in range(3):
            report(dict(status="completed", accepted=False))
            assert a.worker.archive_shards == 1

    monkeypatch.setattr(parallel_pool, "train", learn)
    a.job = dict(id="reader", status="running")
    a._learn(a.job["id"])
    assert a.job["status"] == "completed" and a._attempts == 3
    assert all(a.worker.read(a.pipe.space, d) == raw for d, raw in old.items())
