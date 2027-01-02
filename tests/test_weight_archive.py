"""Migration from preview compressed files to the current model only."""
import json
import shutil

import pytest

from test_parallel_pool import sessions
from test_current_weights import drain, legacy
from velveteen import layer_delta, weight_archive as archive
from velveteen.parallel_worker import StorageFull, Worker, archive_base


def inventory(pool):
    return {"sha256:" + p.stem: p.read_bytes() for p in pool.worker.root.glob("*/*.safetensors")}


def preview(pool, tmp_path):
    """Produce one old on-disk representation without a production archive writer."""
    legacy(pool, tmp_path)
    p, w = pool.pipe, pool.worker
    old = inventory(pool)
    tip = p.state["previous"]
    bases = {}
    while tip != p.space:
        body = p.journal.read(tip)
        for i, d in enumerate(body["digests"]):
            if archive_base(d):
                bases[i] = d
            elif i in bases:
                base = bases[i]
                payload = layer_delta.pack(old[base], old[d])
                if payload is None:
                    continue
                path = w._path(p.space, d)
                path.with_suffix(".vd1").write_bytes(bytes.fromhex(base[7:]) + payload)
                path.unlink()
                pool.worker = p.worker = Worker(w.root, w.budget, allow_training=True)
                assert p.worker.read(p.space, d) == old[d]
                return old, i, d, base, tip
        tip = body["previous"]
    pytest.fail("fixture lacks an eligible historical pair")


def test_preview_migration_preserves_exact_scores_and_retires_dependency_last(sessions, tmp_path):
    from velveteen.network_retention import _measure

    a, _, _ = sessions
    old, i, d, base, tip = preview(a, tmp_path)
    p = a.pipe
    expected = _measure(p, p.journal.read(tip))
    # Advance once to capture the old preview files in the migration snapshot.
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    drain(a)
    assert p.study_records.read(p, tip) == expected
    assert not p.worker.present(p.space, base) and not p.worker.present(p.space, d)


@pytest.mark.parametrize("damage", ["base", "trailing", "cycle", "symlink"])
def test_broken_archive_never_serves_or_acknowledges_bad_bytes(sessions, tmp_path, damage):
    a, b, _ = sessions
    old, i, d, base, _ = preview(a, tmp_path)
    p, w = a.pipe, a.worker
    path = w._path(p.space, d)
    packed = path.with_suffix(".vd1")
    raw = old[d]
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
    old, *_ = preview(a, tmp_path)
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
    assert archive.restore_workspace(workspace) == 1
    assert archive.restore_workspace(workspace) == 0
    w = Worker(store / "shards", a.worker.budget)
    assert not list(w.root.glob("*/*.vd1"))
    assert w.used == sum(map(len, old.values()))
    assert all(w._path(a.pipe.space, d).read_bytes() == raw for d, raw in old.items())
