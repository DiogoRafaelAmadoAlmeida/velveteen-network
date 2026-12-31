"""Private fixtures only. No mirror or real workspace is opened."""
import json
import sqlite3
from contextlib import closing
from threading import Event

import pytest

from test_book_discovery import mirror
from test_parallel_learning import lab, run
from test_parallel_pool import sessions, restart
from test_parallel_storage import durable
from velveteen import enrollment as en, parallel_pool
from velveteen.book_queue import BookQueue
from velveteen.dataset import sha256_bytes
from velveteen.parallel_learning import train
from velveteen.shared_history import _provenance
from velveteen.study_guard import StudyGuard
from velveteen.study_material import SUBJECTS, TITLES, probes, unit
from velveteen.study_progress import StudyProgress
from velveteen.tokenizer import UNK_ID


def mixed(pool, steps=1, **opts):
    return train(pool.pipe, pool.identity, pool.evaluation, discover_books=True, mixed_curriculum=True,
                 steps=steps, cancel=opts.pop("cancel", Event()), report=opts.pop("report", lambda e: None), **opts)


def rows(pipe, sql):
    with closing(sqlite3.connect(pipe.root / "books.sqlite3")) as db:
        return db.execute(sql).fetchall()


def test_source_manifest_and_training_holdout_separation(lab):
    held = {text for group in probes().values() for text in group}
    assert len(held) == 56
    seen = set()
    for topic in SUBJECTS:
        count = unit(topic, 0).count
        texts = set()
        for i in range(count):
            data = unit(topic, i).data
            m = data.manifest
            assert m["dataset_id"] not in seen
            seen.add(m["dataset_id"])
            assert en.digest({k: v for k, v in m.items() if k != "dataset_id"}) == m["dataset_id"]
            assert m["train"] == en.digest(data.train_documents)
            assert m["validation"] == en.digest(data.validation_documents)
            assert "CC0" in m["license"] and TITLES[topic] in m["source"]
            assert set(data.validation_documents) <= held
            assert texts.isdisjoint(data.train_documents) and held.isdisjoint(data.train_documents)
            if topic == "contemporary":
                assert len(m["references"]) == len(data.train_documents)
            texts.update(data.train_documents)
        assert len(texts) == (72 if topic == "contemporary" else 4096)
    for text in unit("languages", 0).data.train_documents:
        ids = lab.pipe.tokenizer.encode(text)
        assert UNK_ID not in ids and lab.pipe.tokenizer.decode(ids) == text


def test_rotate_mid_book_then_resume_instead_of_skipping_a_window(sessions, mirror):
    a = sessions[0]
    prior = train(a.pipe, a.identity, a.evaluation, discover_books=True, steps=1,
                  cancel=Event(), report=lambda _: None)
    width = a.pipe.config.context_length
    assert prior["reading"]["position"] == width
    oldtip = a.pipe.tip
    raw = a.pipe.journal.raw(oldtip)
    events = []
    mixed(a, 5, report=events.append)
    fresh = restart(a)
    try:
        assert fresh.pipe.study_guard.limits == a.pipe.study_guard.limits
        mixed(fresh, 8, report=events.append)
        results = [e for e in events if e["status"] == "completed"]
        assert [e["study"]["subject"] for e in results[::2]] == [*SUBJECTS, SUBJECTS[0]]
        total = prior["reading"]["total"]
        assert [e["reading"]["position"] for e in results[1::2]] == [min(i*width, total) for i in range(2, 8)]
        assert all(e["provenance"]["book"] == prior["provenance"]["book"] for e in results[1::2])
        for e in results[::2]:
            assert "reader" not in e["provenance"] and "reading" not in e
            _provenance(e["provenance"], fresh.pipe.journal.evaluation)
        assert results[-1]["study"]["position"] == width * 2
        assert fresh.pipe.journal.raw(oldtip) == raw
        assert fresh.pipe.journal.verify(fresh.pipe.tip)["generation"] == prior["generation"] + sum(
            int(e["accepted"]) for e in results)
        assert rows(fresh.pipe, "SELECT COUNT(*) FROM study_position") == [(6,)]
        assert rows(fresh.pipe, "SELECT COUNT(*) FROM study_pending") == [(0,)]
        assert rows(fresh.pipe, "SELECT COUNT(*) FROM book_pending") == [(0,)]
        assert mirror.fetch.call_count == 1
    finally:
        fresh.close()


def test_book_overlapping_reserved_text_does_not_block_the_reader(sessions, mirror):
    a = sessions[0]
    fetch = mirror.fetch.side_effect

    def overlap(number, path, cancel):
        data = fetch(number, path, cancel)
        if number == 123:
            text = probes()["literature"][0]
            data.train_documents[:] = [text]
            data.manifest.update(train_documents=1, train_sha256=sha256_bytes((text + "\n").encode()))
            del data.manifest["dataset_id"]
            data.manifest["dataset_id"] = en.digest(data.manifest)
        return data

    mirror.fetch.side_effect = overlap
    result = mixed(a, 2)
    assert result["provenance"]["reader"] == "pg-book-124"
    assert rows(a.pipe, "SELECT id FROM editions") == [(124,)]


def test_mixed_mode_works_during_outage_and_book_only_keeps_its_behavior(lab, monkeypatch):
    monkeypatch.setattr(BookQueue, "acquire", lambda *args: (None, 60))
    run(lab, dataset=None, discover_books=True, mixed_curriculum=True, steps=7)
    results = [e for e in lab.events if e["status"] == "completed"]
    assert [r["study"]["subject"] for r in results] == [*SUBJECTS, SUBJECTS[0]]
    assert not rows(lab.pipe, "SELECT * FROM editions")
    assert rows(lab.pipe, "SELECT SUM(attempts) FROM study_position") == [(7,)]
    assert results[-1]["study"]["position"] == 2 * lab.pipe.config.context_length


def test_new_subject_inherits_smaller_book_rate_without_changing_it(lab, mirror):
    run(lab, dataset=None, discover_books=True, lr=.00004)
    before = rows(lab.pipe, "SELECT rate,streak FROM book_rate")
    assert before[0][0] == .00004
    result = run(lab, dataset=None, discover_books=True, mixed_curriculum=True)
    assert result["lr"] == .00004
    assert rows(lab.pipe, "SELECT rate,streak FROM book_rate") == before


def test_guard_rejects_bad_topic_or_regression_before_promotion(sessions, monkeypatch):
    a = sessions[0]
    selected, files = a.pipe.tip, durable(a.worker)
    decisions = []
    def scores(self, pipe, state, cancel=None):
        values = {k: 5. for k in probes()}
        if "_trial" in state:
            values.update(mathematics=4., science=5.1)
            decisions.append("regression")
        return values
    monkeypatch.setattr(StudyGuard, "measure", scores)
    monkeypatch.setattr(a.pipe, "_evaluate", lambda state, windows: 3.9 if "_trial" in state else 4.)
    result = mixed(a)
    assert decisions and not result["accepted"] and result["study"]["position"] > 0
    assert a.pipe.tip == selected and files == durable(a.worker) and not a.worker.trials
    guard = a.pipe.study_guard
    monkeypatch.setattr(guard, "measure", lambda *args: dict(guard.limits))
    assert not guard.accepts(a.pipe, a.pipe.state, "mathematics")


def test_peer_and_restart_cannot_bypass_existing_baseline(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    guard = StudyGuard.open(a.pipe, a.pipe.journal.evaluation, enable=True)
    again = restart(a)
    try:
        assert again.pipe.study_guard.limits == guard.limits
        assert b.train_once(tmp_path / "lesson")["accepted"]
        body = again.pipe.journal.sync(b.pipe.tip, b.pipe.journal.raw)
        for digest in body["digests"]:
            again.worker._store(again.pipe.space, b.worker.read(b.pipe.space, digest))
        monkeypatch.setattr(again.pipe.study_guard, "accepts", lambda *a: False)
        assert not again.pipe.adopt(b.pipe.tip, body)
        assert again.pipe.tip == a.pipe.tip
        monkeypatch.setattr(again.pipe, "_measure", lambda *a: pytest.fail("measured the same refusal twice"))
        assert not again.pipe.adopt(b.pipe.tip, body)
        path = again.pipe.root / "study-baseline.json"
        saved = json.loads(path.read_bytes())
        saved["body"]["limits"]["science"] += 1
        path.write_text(json.dumps(saved))
        with pytest.raises(ValueError):
            restart(again)
    finally:
        again.close()


def test_stop_before_selection_retries_same_unit(sessions, monkeypatch):
    a = sessions[0]
    def cancel(*args, **kwargs):
        raise InterruptedError
    with monkeypatch.context() as m:
        m.setattr(a.pipe, "train_step", cancel)
        with pytest.raises(InterruptedError):
            mixed(a)
    expected, = rows(a.pipe, "SELECT dataset FROM study_pending")[0]
    assert not rows(a.pipe, "SELECT * FROM study_position")
    again = restart(a)
    try:
        result = mixed(again)
        assert result["provenance"]["dataset"] == expected
        assert result["study"]["attempted"] == 1
    finally:
        again.close()


def test_crash_after_accepted_selection_reconciles_exactly_once(sessions, mirror, monkeypatch):
    a = sessions[0]
    def crash(*args, **kwargs):
        raise InterruptedError
    with monkeypatch.context() as m:
        m.setattr(a.pipe, "_evaluate", lambda state, windows: 3.9 if "_trial" in state else 4.)
        m.setattr(StudyGuard, "accepts", lambda *args: True)
        m.setattr(StudyProgress, "finish", crash)
        with pytest.raises(InterruptedError):
            mixed(a)
    assert a.pipe.state["generation"] == 1
    assert rows(a.pipe, "SELECT COUNT(*) FROM study_pending") == [(1,)]
    again = restart(a)
    try:
        with monkeypatch.context() as m:
            m.setattr(again.pipe, "train_step", crash)
            with pytest.raises(InterruptedError):
                mixed(again)
        assert rows(again.pipe, "SELECT attempts,accepted FROM study_position") == [(1, 1)]
        assert not rows(again.pipe, "SELECT * FROM study_pending")
        assert rows(again.pipe, "SELECT position FROM book_coverage") == [(0,)]
    finally:
        again.close()


def test_consent_is_local_and_explicit_for_mixed_study(sessions, monkeypatch):
    a = sessions[0]
    start = {"confirm_train": True, "confirm_internet": True}
    for invalid in ("yes", 1, None):
        with pytest.raises(ValueError):
            a.post("/api/training", dict(start, mixed_curriculum=invalid))
    called = []
    monkeypatch.setattr(parallel_pool, "train", lambda *args, **kwargs: called.append(kwargs["mixed_curriculum"]))
    for payload in (start, dict(start, mixed_curriculum=True)):
        a.post("/api/training", payload)
        a.training_thread.join(3)
    assert called == [False, True] and "mixed_curriculum" not in a._hello()
    with pytest.raises(ValueError, match="requires book discovery"):
        train(a.pipe, a.identity, a.evaluation, dataset=a.seed, mixed_curriculum=True, cancel=Event(), report=print)
