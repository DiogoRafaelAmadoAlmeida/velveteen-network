"""Automatic private weight cleanup. All identities and shards are disposable."""
import json
from pathlib import Path

import pytest

from test_parallel_pool import CHAT, online, restart, sessions
from velveteen import enrollment as en, shared_model


def files(pool):
    return {"sha256:" + p.stem: p.stat().st_size for p in pool.worker.root.glob("*/*.safetensors")}


def learn(pool, tmp_path):
    result = pool.train_once(tmp_path / "lesson", lr=.001)
    assert result["accepted"]
    return set(pool.pipe.state["digests"])


def test_remote_requests_cannot_delete(sessions, tmp_path):
    a, b, _ = sessions
    before = learn(a, tmp_path)
    assert a.pipe._receipt.exists()
    with pytest.raises(ValueError, match="unknown shared operation"):
        a.pipe.serve(b.pipe.owner, "retire_history", {"files": list(before)}, b"")
    assert not a.worker.reclaimed_history_bytes and before <= files(a).keys()


def test_consecutive_solo_steps_compact_and_late_joiner_can_replay(sessions, tmp_path, monkeypatch):
    a, b, archive = sessions
    # Compare against a copy that retains every intermediate weight.
    monkeypatch.setattr(archive.pipe, "_compact", lambda candidate: None)
    seed = files(a)
    selected = learn(a, tmp_path)
    assert learn(archive, tmp_path) == selected
    initial = files(a)
    parent = a.pipe.tip
    for generation in range(2, 5):
        current = learn(a, tmp_path)
        assert learn(archive, tmp_path) == current
        assert a.pipe.state["loss"] == archive.pipe.state["loss"]
        assert archive.worker.used - a.worker.used == a.worker.reclaimed_history_bytes
        assert files(a).keys() == seed.keys() | current
        assert a.pipe.journal.verify(a.pipe.tip)["generation"] == generation
        assert a.worker.used == sum(files(a).values())
        assert not {key[1] for key in a.worker.cache} - current
        assert a.worker.current_bytes == sum(row[2] for row in a.worker.cache.values())
        assert a.worker.reclaimed_history_shards == (generation - 1) * len(selected)
        assert a.worker.reclaimed_history_bytes == (generation - 1) * sum(initial[d] for d in selected)
        assert a.worker.reclaimed_bytes == a.worker.reclaimed_shards == 0
    assert not selected.intersection(files(a))
    assert a.pipe.journal.verify(parent)["generation"] == 1
    assert a.post("/api/chat", CHAT)["generation"] == 4
    online(a, b)
    assert b.status()["network_generation"] == b.model["generation"] == 4
    assert b.pipe.journal.verify(parent)["generation"] == 1
    assert b.status()["backed_up"] and b.post("/api/chat", CHAT)["generation"] == 4


def test_only_newly_created_files_are_eligible_across_restarts(sessions, tmp_path):
    a, b, _ = sessions
    # Put an identical pre-existing stage in a's store before its first update.
    learn(b, tmp_path)
    existing = b.pipe.state["digests"][1]
    a.worker._store(a.pipe.space, b.worker.read(b.pipe.space, existing))
    unknown = a.worker._store(a.pipe.space, b"unclassified")
    first = learn(a, tmp_path)
    assert existing in first
    a.close()
    restored = restart(a)
    try:
        second = learn(restored, tmp_path)
        assert first.intersection(files(restored)) == {existing}
        assert files(restored).keys() == restored.pipe._seed_digests | {existing, unknown} | second
        assert restored.worker.used == sum(files(restored).values())
    finally:
        restored.close()


@pytest.mark.parametrize("legacy", [None, False, True, "damaged"])
def test_upgrade_preserves_archives_and_automatically_retires_new_weights(sessions, tmp_path, monkeypatch, legacy):
    a, _, _ = sessions
    # Simulate an older workspace with accepted weights and no file receipts.
    with monkeypatch.context() as m:
        m.setattr(a.pipe, "_compact", lambda candidate: None)
        learn(a, tmp_path)
        learn(a, tmp_path)
    policy = a.root / "retention.json"
    if type(legacy) is bool:
        body = dict(compact_history=legacy, genesis=a.pipe.space)
        signature = en.sign(a.pipe.key, "velveteen-local-history-cleanup-v1", body)
        policy.write_text(json.dumps(dict(body=body, signature=signature)))
    elif legacy == "damaged":
        policy.write_bytes(b"{")
    raw = policy.read_bytes() if policy.exists() else None
    archived, tip, reply = files(a), a.pipe.tip, a.post("/api/chat", CHAT)
    a.close()
    updated = restart(a)
    try:
        assert files(updated) == archived and updated.pipe.tip == tip
        assert updated.post("/api/chat", CHAT) == reply
        previous = learn(updated, tmp_path)
        assert files(updated).keys() == archived.keys() | previous
        selected = learn(updated, tmp_path)
        assert files(updated).keys() == archived.keys() | selected
        assert updated.pipe.journal.verify(tip)["generation"] == 2
        assert updated.pipe.journal.verify(updated.pipe.tip)["generation"] == 4
        assert (policy.read_bytes() if policy.exists() else None) == raw
    finally:
        updated.close()


def test_adopting_another_branch_keeps_signed_history_and_local_measurements(sessions, tmp_path):
    a, b, _ = sessions
    branch = learn(a, tmp_path)
    original = a.pipe.tip
    for _ in range(2):
        assert b.train_once(tmp_path / "lesson", lr=.01)["accepted"]
    online(a, b)
    assert a.pipe.tip == b.pipe.tip and a.pipe.state["generation"] == 2
    assert a.pipe.journal.verify(original)["generation"] == 1
    assert not branch.intersection(files(a))
    assert a.pipe.study_records.read(a.pipe, original)
    assert a.cleanup.freed > 0
    assert not a.worker.reclaimed_history_shards


@pytest.mark.parametrize("event", ["damaged_receipt", "linked_temp", "replaced_file", "peer",
                                   "expired", "pending", "distributed"])
def test_uncertain_ownership_preserves_previous_files(sessions, tmp_path, event):
    a, b, _ = sessions
    prior = learn(a, tmp_path)
    if event == "damaged_receipt":
        saved = json.loads(a.pipe._receipt.read_bytes())
        saved["signature"] = "0" * 192
        a.pipe._receipt.write_text(json.dumps(saved))
    elif event == "linked_temp":
        temp = a.pipe._receipt.with_suffix(".tmp")
        temp.hardlink_to(a.worker._path(a.pipe.space, next(iter(a.pipe._seed_digests))))
    elif event == "replaced_file":
        for digest in prior:
            p = a.worker._path(a.pipe.space, digest)
            p.with_suffix(".new").write_bytes(p.read_bytes())
            p.with_suffix(".new").replace(p)
    elif event == "peer":
        a.pipe.serve(b.pipe.owner, "stored", a.pipe._meta(0, next(iter(prior))), b"")
        assert not a.pipe._receipt.exists()
    elif event == "expired":
        a._remember(b.pipe.owner, b._hello())
        assert not a.pipe._receipt.exists()
        a.online.clear()
    elif event == "pending":
        a.pending[b.pipe.owner] = "sha256:" + "f" * 64
    else:
        online(a, b)
    learn(a, tmp_path)
    assert prior <= files(a).keys()
    assert not a.worker.reclaimed_history_bytes
    # The packaged seed must remain independently readable even if
    # maintenance already removed its duplicate shard files.
    from velveteen.parallel_worker import content
    for i, digest in enumerate(a.pipe.journal.read(a.pipe.space)["digests"]):
        assert content(a.pipe._read(i, digest, [])) == digest


@pytest.mark.parametrize("damage", ["write_pointer", "read_pointer", "read_shard", "write_receipt"])
def test_failures_before_removal_never_erase_parent(sessions, tmp_path, monkeypatch, damage):
    a, _, _ = sessions
    first = learn(a, tmp_path)
    pointer = a.pipe.tip
    durable = shared_model._durable_json
    original = a.worker.read

    def write(path, data):
        if ((path == a.pipe.path and damage == "write_pointer")
                or (path == a.pipe._receipt and damage == "write_receipt")):
            raise OSError("disk unavailable")
        durable(path, data)
        if path == a.pipe.path and damage == "read_pointer":
            path.write_text("{}")

    def read(owner, digest):
        if damage == "read_shard" and a.pipe.tip != pointer:
            raise ValueError("unavailable replacement")
        return original(owner, digest)

    monkeypatch.setattr(shared_model, "_durable_json", write)
    monkeypatch.setattr(a.worker, "read", read)
    if damage == "write_pointer":
        with pytest.raises(OSError):
            learn(a, tmp_path)
        assert a.pipe.tip == pointer
    else:
        learn(a, tmp_path)
        assert a.pipe.tip != pointer
    assert first <= files(a).keys() and not a.worker.reclaimed_history_shards
    assert sum(files(a).values()) == a.worker.used


def test_partial_cleanup_failure_accounts_only_for_successful_unlinks(sessions, tmp_path, monkeypatch):
    a, _, _ = sessions
    first = learn(a, tmp_path)
    old = files(a)
    unlink = Path.unlink
    removed = []

    def remove(path, *args, **kwargs):
        digest = "sha256:" + path.stem
        if digest in first:
            if removed:
                raise OSError("file busy")
            removed.append(digest)
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", remove)
    latest = learn(a, tmp_path)
    assert len(removed) == a.worker.reclaimed_history_shards == 1
    assert a.worker.reclaimed_history_bytes == old[removed[0]]
    assert latest <= files(a).keys()
    assert a.worker.used == sum(files(a).values())
    assert a.pipe.journal.verify(a.pipe.tip)["generation"] == 2


def test_peer_contact_during_publication_protects_both_revisions(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    first = learn(a, tmp_path)
    select = a.pipe._select

    def select_and_share(*args):
        result = select(*args)
        digest = a.pipe.state["digests"][0]
        receipt, _ = a.pipe.serve(b.pipe.owner, "stored", a.pipe._meta(0, digest), b"")
        assert receipt["present"]
        return result

    with monkeypatch.context() as m:
        m.setattr(a.pipe, "_select", select_and_share)
        second = learn(a, tmp_path)
    assert not a.pipe._receipt.exists()
    learn(a, tmp_path)
    assert first | second <= files(a).keys()
    assert not a.worker.reclaimed_history_shards
