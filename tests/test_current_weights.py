"""Current-only storage on disposable shared workspaces."""
from pathlib import Path
import json

import pytest

from test_parallel_pool import CHAT, online, restart, sessions
from test_network_retention import mixed
from velveteen import network_retention as nr


def files(a):
    return {"sha256:" + p.stem for p in a.worker.root.glob("*/*.safetensors")}


def drain(a):
    for _ in range(500):
        a.refresh(a.wire.refresh())
        if files(a) == set(a.pipe.state["digests"]) and not list(a.worker.root.glob("*/*.vd1")):
            break
    assert files(a) == set(a.pipe.state["digests"])
    assert not list(a.worker.root.glob("*/*.vd1"))
    assert a.worker.used == sum(len(a.worker.read(a.pipe.space, d)) for d in files(a))


def legacy(a, tmp_path, steps=12):
    from velveteen.parallel_learning import train
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(a.pipe, "_compact", lambda state: None)
        train(a.pipe, a.identity, a.evaluation, dataset=tmp_path / "lesson", steps=steps,
              start_offset=0, lr=.001, cancel=a.cancel, report=lambda _: None)
    a._snapshot()


def test_upgrade_keeps_only_selected_and_proves_late_anchor_after_restart(sessions, tmp_path):
    a, b, _ = sessions
    legacy(a, tmp_path)
    tip = a.pipe.tip
    body = a.pipe.journal.read(tip)
    for _ in range(7):
        anchor = body["previous"]
        body = a.pipe.journal.read(anchor)
    expected = nr._measure(a.pipe, body)
    original = mixed(a).limits
    baseline = (a.pipe.root / "study-baseline.json").read_bytes()
    reply = a.post("/api/chat", CHAT)
    history = {p.name: p.read_bytes() for p in a.pipe.journal.root.iterdir()}
    before = a.worker.used
    drain(a)
    assert a.worker.used < before / 5
    assert a.post("/api/chat", CHAT) == reply
    assert history == {p.name: p.read_bytes() for p in a.pipe.journal.root.iterdir()}
    a.close()
    again = restart(a)
    try:
        assert again.pipe.tip == tip and files(again) == set(again.pipe.state["digests"])
        assert (again.pipe.root / "study-baseline.json").read_bytes() == baseline
        assert again.pipe.study_guard.limits == original
        row = dict(tip=tip, study_anchor=anchor, limits={"science": 0.}, scores={"mathematics": 99.})
        again.retention.update(again.pipe, {b.pipe.owner: row}, {})
        assert again.pipe.study_guard.network_limits == expected
        assert not again.retention.status["estimated"]
        assert again.retention.detail(b.pipe.owner, row)["retention"] == "measured"
        assert not again.retention.request
    finally:
        again.close()


def test_continuous_distributed_updates_and_growth_settle_to_one_model(sessions, tmp_path, monkeypatch):
    # Force transfers and placement changes to overlap the initial walk.
    from velveteen import weight_archive
    monkeypatch.setattr(weight_archive, "MAX_RECORDS", 5)
    a, b, late = sessions
    online(a, b)
    for i in range(6):
        assert a.train_once(tmp_path / "lesson", lr=.001, start=i % 4)["accepted"]
        online(a, b)
        for p in (a, b):
            drain(p)
            assert p.status()["synced"] and p.pipe.tip == a.pipe.tip
            assert p.worker.used == sum(f.stat().st_size for f in p.worker.root.glob("*/*.safetensors"))
    online(a, b, late)
    for p in sessions:
        p.refresh(p.wire.refresh())
    for p in sessions:
        drain(p)
    assert late.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    online(*sessions)
    for p in sessions:
        drain(p)
        assert p.status()["synced"] and p.pipe.tip == late.pipe.tip
        assert p.post("/api/chat", CHAT)["text"] == a.post("/api/chat", CHAT)["text"]


@pytest.mark.parametrize("damage", ["signature", "changed_tip", "peer", "numbers", "probe", "link"])
def test_no_forged_receipt_can_supply_limits(sessions, tmp_path, damage):
    from velveteen import enrollment as en

    a, b, _ = sessions
    legacy(a, tmp_path, 3)
    anchor = a.pipe.state["previous"]
    drain(a)
    p = a.pipe
    guard = mixed(a)
    path = p.study_records._file(anchor)
    saved = json.loads(path.read_bytes())
    body = saved["body"]
    if damage == "changed_tip":
        body["tip"] = p.tip
    elif damage == "numbers":
        body["scores"]["science"] = -1
    elif damage == "probe":
        body["binding"] = "sha256:" + "0" * 64
    key = b.pipe.key if damage == "peer" else p.key
    saved["signature"] = en.sign(key, nr.SCORE_DOMAIN, body)
    if damage == "signature":
        saved["signature"] = "0" * 192
    path.write_text(json.dumps(saved))
    if damage == "link":
        other = tmp_path / "external"
        path.rename(other)
        path.symlink_to(other)
    with pytest.raises(ValueError):
        p.study_records.read(p, anchor)
    info = nr.NetworkRetention()
    row = dict(tip=anchor, study_anchor=anchor, scores=body["scores"], limits=body["scores"])
    info.update(p, {b.pipe.owner: row}, {anchor: 2})
    assert info.status["state"] == "missing" and not guard.network_limits


def test_preexisting_gap_uses_verified_selection_with_no_second_tolerance(sessions, tmp_path):
    a, b, _ = sessions
    legacy(a, tmp_path, 4)
    p = a.pipe
    selected = p.state["previous"]
    anchor = p.journal.read(selected)["previous"]
    expected = nr._measure(p, p.journal.read(selected))
    # Simulate one legacy baseline file already absent before migration.
    d = p.journal.read(anchor)["digests"][1]
    f = p.worker._path(p.space, d)
    p.worker.used -= f.stat().st_size
    f.rename(tmp_path / "legacy-missing")
    drain(a)
    guard = mixed(a)
    n = nr.NetworkRetention()
    row = dict(tip=selected, study_anchor=anchor, limits={"science": 1.})
    for _ in range(2):
        n.update(p, {b.pipe.owner: row}, {selected: 3})
    assert n.status["estimated"] and n.status["missing"] == 1
    assert guard.network_limits == guard.network_ceilings == expected
    assert not guard.helps_recovery(expected, dict(expected, science=expected["science"] + 1e-7))
    assert p.study_records.read(p, anchor) is None


@pytest.mark.parametrize("event", ["pointer", "trial", "pending", "current", "exam", "baseline",
                                   "record_write", "receipt", "link", "interrupted"])
def test_retirement_fails_closed(sessions, tmp_path, event, monkeypatch):
    a, b, _ = sessions
    legacy(a, tmp_path, 3)
    p, w = a.pipe, a.worker
    guard = mixed(a)
    prior = p.state["previous"]
    old = set(p.journal.read(prior)["digests"])
    current = set(p.state["digests"])
    src = w._path(p.space, next(iter(old)))

    def fail(*args):
        raise OSError("no space")

    if event == "pointer":
        p.path.write_text("{}")
    elif event == "trial":
        w._stage(p.space, p.tip, 1, src.read_bytes())
    elif event == "pending":
        a.pending[b.pipe.owner] = prior
    elif event == "current":
        target = w._path(p.space, next(iter(current)))
        target.write_bytes(b"x" * target.stat().st_size)
    elif event == "exam":
        monkeypatch.setattr(p, "_measure", lambda *_: 1000.)
    elif event == "baseline":
        guard.limits["science"] = 0.
    elif event == "record_write":
        monkeypatch.setattr(nr, "_durable_json", fail)
    elif event == "receipt":
        p.study_records.preserve(p, prior, p.journal.read(prior))
        p.study_records._file(prior).write_text("{}")
    elif event == "link":
        (tmp_path / "linked").hardlink_to(src)
    elif event == "interrupted":
        monkeypatch.setattr(Path, "unlink", fail)
    for _ in range(4):
        a.cleanup.advance(a)
    assert old | current <= files(a)
    assert not a.cleanup.freed
    if event == "trial":
        w._discard((p.space, p.tip))
    assert w.used == sum(f.stat().st_size for f in w.root.glob("*/*.safetensors"))


def test_bounded_scan_rechecks_current_and_recovers_after_interruption(sessions, tmp_path, monkeypatch):
    from velveteen import weight_archive

    a, b, _ = sessions
    legacy(a, tmp_path, 4)
    monkeypatch.setattr(weight_archive, "MAX_LAYERS", 1)
    first = a.pipe.tip
    original = files(a)
    for _ in range(20):
        a.cleanup.advance(a)
        if a.cleanup.removed:
            break
    assert a.cleanup.walk and a.cleanup.removed == 1
    assert len(files(a)) == len(original) - 1
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    for _ in range(4):
        count = a.cleanup.removed
        a.cleanup.advance(a)
        assert a.cleanup.removed <= count + 1
        assert set(a.pipe.state["digests"]) <= files(a)
    a.close()
    again = restart(a)
    try:
        drain(again)
        assert again.pipe.study_records.read(again.pipe, first)
        assert again.pipe.journal.verify(again.pipe.tip)["generation"] == 5
        with pytest.raises(ValueError, match="unknown shared operation"):
            again.pipe.serve(b.pipe.owner, "cleanup", {"tip": first}, b"")
    finally:
        again.close()


def test_peer_current_head_and_active_transfers_are_excluded(sessions, tmp_path):
    a, b, _ = sessions
    legacy(a, tmp_path, 4)
    anchor = a.pipe.state["previous"]
    a._remember(b.pipe.owner, dict(b._hello(), tip=anchor))
    for _ in range(20):
        a.cleanup.advance(a)
    old = set(a.pipe.journal.read(anchor)["digests"])
    assert old <= files(a)
    assert a.pipe.study_records.read(a.pipe, anchor)
    a._remember(b.pipe.owner, dict(b._hello(), tip=a.pipe.tip))
    for _ in range(20):
        a.cleanup.advance(a)
    assert not old.intersection(files(a))


def test_full_disk_can_retire_existing_weights_without_new_training(sessions, tmp_path):
    a, _, _ = sessions
    legacy(a, tmp_path, 4)
    w, p = a.worker, a.pipe
    old = p.state["previous"]
    d = p.journal.read(old)["digests"][1]
    # A legitimate copy restored after the pointer has newer filesystem times.
    src = w._path(p.space, d)
    src.write_bytes(src.read_bytes())
    w.set_disk_budget(w.used)
    assert w.storage_blocked and a.job["status"] == "idle"
    drain(a)
    assert not w.storage_blocked and a.job["status"] == "idle"
    assert p.study_records.read(p, old)


def test_refuse_unrelated_files_and_newer_unselected_work(sessions, tmp_path):
    a, b, _ = sessions
    legacy(a, tmp_path, 3)
    legacy(b, tmp_path, 5)
    w, p = a.worker, a.pipe
    # Another holder has announced a newer signed version. It has not yet
    # passed this reader's independent adoption gate.
    p.journal.sync(b.pipe.tip, b.pipe.journal.raw)
    for d in b.pipe.state["digests"]:
        w._store(p.space, b.worker.read(p.space, d))
    foreign = w._store(b.pipe.owner, b"other namespace")
    unknown = w._store(p.space, b"not a stage")
    p.path.write_bytes(p.path.read_bytes())
    for _ in range(50):
        a.cleanup.advance(a)
        if not a.cleanup.walk:
            break
    assert a.cleanup.freed and a.cleanup.deferred
    assert w.read(b.pipe.owner, foreign) == b"other namespace"
    assert w.read(p.space, unknown) == b"not a stage"
    assert files(a) >= set(p.state["digests"]) | set(b.pipe.state["digests"])


def test_signed_gate_result_persists_even_when_a_stage_is_later_missing(sessions, tmp_path):
    a, b, _ = sessions
    online(a, b)
    guard = mixed(a)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    p = a.pipe
    expected = guard.selected_scores(p.state)
    assert expected and p.study_records.read(p, p.tip) == expected
    # A different host may later be responsible for this stage. No weights
    # or scores received from it can replace the locally signed evidence.
    d = p.state["digests"][1]
    path = a.worker._path(p.space, d)
    path.rename(tmp_path / "elsewhere")
    assert nr.StudyRecords(p).read(p, p.tip) == expected
    assert not ({"limits", "scores", "cleanup_bytes", "cleanup_shards"} & a._hello().keys())
