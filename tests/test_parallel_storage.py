"""Accepted history, including other people's copies, is never a cleanup target."""
from threading import Event

import pytest

from test_parallel_pool import CHAT, online, restart, sessions
from test_model_parallel import lab
from velveteen.parallel_worker import StorageFull, Worker, content


def durable(worker):
    files = {f.relative_to(worker.root): f.read_bytes() for f in worker.root.glob("*/*.safetensors")}
    assert all(content(raw)[7:] == path.stem for path, raw in files.items())
    return files


def settled(worker, before):
    assert not worker.trials and not worker.tapes
    files = durable(worker)
    assert files == before
    assert sum(map(len, files.values())) == worker.used


@pytest.mark.parametrize("count", (1, 2, 3))
def test_repeated_rejections_preserve_every_version_and_backup(sessions, count, tmp_path, monkeypatch):
    peers = sessions[:count]
    online(*peers)
    first = peers[0]
    assert first.train_once(tmp_path / "lesson")["accepted"]
    online(*peers)
    tip = first.pipe.tip
    records = {p.name: p.read_bytes() for p in first.pipe.journal.root.iterdir()}
    # An unindexed backup from an earlier peer is indistinguishable from an
    # orphan in an upgraded workspace. Never infer rejection from a missing link.
    first.worker._store(first.pipe.space, b"opaque legacy data")
    snapshots = [durable(p.worker) for p in peers]
    workers = [p.worker for p in peers]
    before_bytes = sum(w.used for w in workers)
    previous = first.pipe._evaluate
    peak = []

    def reject(state, windows):
        measured = previous(state, windows)
        if "_trial" in state:
            assert sum(w.used for w in workers) > before_bytes
            assert [durable(w) for w in workers] == snapshots
            peak.append(sum(w.used for w in workers) - before_bytes)
            return measured + 100
        return measured

    monkeypatch.setattr(first.pipe, "_evaluate", reject)
    for offset in range(4):
        result = first.train_once(tmp_path / "lesson", start=offset)
        assert not result["accepted"] and first.pipe.tip == tip
        for w, snapshot in zip(workers, snapshots):
            settled(w, snapshot)
        assert {p.name: p.read_bytes() for p in first.pipe.journal.root.iterdir()} == records
    assert len(peak) == 4 and len(set(peak)) == 1
    assert sum(w.reclaimed_bytes for w in workers) == sum(peak)
    assert sum(w.reclaimed_shards for w in workers) == 4 * first.model["layers"]
    assert first.post("/api/chat", CHAT)["revision"] == tip
    assert first.pipe.journal.verify(tip)["generation"] == 1
    for p, snapshot in zip(peers, snapshots):
        restored = restart(p)
        try:
            assert restored.pipe.tip == tip
            settled(restored.worker, snapshot)
        finally:
            restored.close()


def test_full_joiner_does_not_trigger_bulk_uploads_during_chat(sessions, tmp_path):
    a, b = sessions[:2]
    online(a)
    assert a.train_once(tmp_path / "lesson")["accepted"]
    expected = a.post("/api/chat", CHAT)
    b.worker.set_disk_budget(b.worker.used)
    online(a, b)
    assert a.pipe.tip != b.pipe.tip and b.status()["storage_blocked"]
    a.wire.calls.clear()
    assert a.post("/api/chat", CHAT) == expected
    assert a.status()["warning"] and not a.status()["synced"]
    assert "disk space" in a.status()["warning"]
    assert a.status()["reader_activity"]["peers"][0]["catchup_status"] == "storage"
    assert not any(op in ("shared/put", "shared/backup") for op, _, _ in a.wire.calls)


def test_full_remote_store_cannot_block_a_complete_verified_chat(sessions, tmp_path, monkeypatch):
    a, b = sessions[:2]
    online(a, b)
    assert a.train_once(tmp_path / "lesson")["accepted"]
    online(a, b)
    expected = a.post("/api/chat", CHAT)
    assert a.status()["synced"] and a.status()["backed_up"]
    # A missing cold backup on a synchronized but full participant still
    # requires a real repair attempt, even with deferred initial placement.
    state = a.pipe.state
    index = next(i for i, hosts in enumerate(state["placements"]) if hosts == [a.pipe.owner])
    cold = b.worker._path(b.pipe.space, state["digests"][index])
    size = cold.stat().st_size
    cold.unlink()
    b.worker.used -= size
    b.worker.set_disk_budget(b.worker.used)
    send = a.wire.call
    refusals = []

    def request(*args, **kwargs):
        try:
            return send(*args, **kwargs)
        except StorageFull:
            refusals.append(args[1])
            raise RuntimeError("RPC listener closed or remote request rejected") from None

    monkeypatch.setattr(a.wire, "call", request)
    assert a.post("/api/chat", CHAT) == expected
    assert refusals == ["shared/backup"] and "last verified model" in a.status()["warning"]
    assert not cold.exists() and not a.status()["backed_up"]


def test_subprecision_update_in_native_drill_is_rejected(sessions, tmp_path):
    a, b = sessions[:2]
    online(a, b)
    saved = [durable(p.worker) for p in (a, b)]
    result = a.train_once(tmp_path / "lesson", lr=1e-80, start=0)
    assert not result["accepted"] and a.model["generation"] == 0
    for p, snapshot in zip((a, b), saved):
        settled(p.worker, snapshot)
    assert a.worker.reclaimed_bytes + b.worker.reclaimed_bytes > 0
    assert a.train_once(tmp_path / "lesson", start=0)["accepted"]


def test_partial_disk_failure_releases_scratch_without_touching_chat(sessions, tmp_path):
    a = sessions[0]
    online(a)
    before = durable(a.worker)
    current = a.pipe.tip
    one_block = len(a.worker.read(a.pipe.space, a.pipe.state["digests"][-1]))
    a.worker.set_disk_budget(a.worker.used + one_block)
    with pytest.raises(StorageFull):
        a.train_once(tmp_path / "lesson")
    assert a.worker.reclaimed_bytes == one_block and a.worker.storage_blocked
    settled(a.worker, before)
    assert a.post("/api/chat", CHAT)["revision"] == current
    a.post("/api/pool/storage", {"storage_gib": 1})
    assert not a.worker.storage_blocked and a.train_once(tmp_path / "lesson")["accepted"]
    assert before.items() <= durable(a.worker).items()


def test_cancellation_after_candidate_evaluation_reclaims_all_copies(lab, monkeypatch):
    make, source, _, ids, targets = lab
    pipe = make(copies=2)
    saved = pipe.import_run(source)
    workers = [pipe.worker, *pipe.wire.remotes.values()]
    snapshots = [durable(w) for w in workers]
    cancel = Event()
    evaluate = pipe._evaluate

    def stop(state, windows):
        score = evaluate(state, windows)
        if "_trial" in state:
            assert any(w.trials for w in workers)
            cancel.set()
        return score

    monkeypatch.setattr(pipe, "_evaluate", stop)
    with pytest.raises(InterruptedError):
        pipe.train_step(ids, targets, holdout=lambda: [(ids, targets)], cancel=cancel)
    for w, snapshot in zip(workers, snapshots):
        settled(w, snapshot)
    assert pipe.restore()["revision"] == saved["revision"]


def test_no_trial_is_signed_if_a_required_promotion_fails(lab):
    make, source, _, ids, targets = lab
    pipe = make(copies=2)
    saved = pipe.import_run(source)
    workers = [pipe.worker, *pipe.wire.remotes.values()]
    before = [durable(w) for w in workers]
    pipe.wire.fail.update((k, "promote") for k in pipe.wire.remotes)
    with pytest.raises(TimeoutError):
        pipe.train_step(ids, targets)
    assert pipe.restore()["revision"] == saved["revision"]
    for w, snapshot in zip(workers, before):
        assert not w.trials and not w.tapes
        assert snapshot.items() <= durable(w).items()
        assert w.used == sum(map(len, durable(w).values()))


def test_temporary_storage_never_appears_in_reopened_store(tmp_path):
    root = tmp_path / "scratch"
    worker = Worker(root, 1 << 20, allow_training=True)
    owner, step = content(b"owner"), content(b"step")
    worker._store(owner, b"accepted")
    before = durable(worker)
    worker._stage(owner, step, 1, b"rejected")
    assert worker.used == 16
    again = Worker(root, worker.budget, allow_training=True)
    settled(again, before)
    worker.handle(owner, "forget", {"step": step})
    settled(worker, before)
