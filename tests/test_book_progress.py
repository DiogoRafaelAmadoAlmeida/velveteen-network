"""Use disposable learners and signed synthetic editions. No public downloads."""
from contextlib import closing
import json
import math
import sqlite3
from threading import Event
from unittest.mock import Mock

import pytest
import torch

from test_book_discovery import mirror
from test_parallel_learning import lab, run
from test_parallel_pool import online, restart, sessions
from test_parallel_storage import durable
from velveteen.book_progress import Cursor, ReadingProgress, adjust
from velveteen.model_parallel import Pipeline
from velveteen.parallel_learning import _pin, train


def query(lab, sql):
    with closing(sqlite3.connect(lab.pipe.root / "books.sqlite3")) as db:
        return db.execute(sql).fetchall()


def read(lab, **kwargs):
    return run(lab, dataset=None, discover_books=True, **kwargs)


@pytest.mark.parametrize("total", [16, 17, 31, 32, 33, 161])
def test_every_next_token_is_a_target_once_including_the_final_word(total):
    stream = torch.arange(total + 1)
    labels = []
    for i, position in enumerate(range(0, total, 16)):
        page = Cursor(123, "test", position, total, i, 0)
        start, inputs, targets = page.window(stream, 16)
        assert inputs.shape == targets.shape == (1, 16)
        assert inputs.tolist() == [list(range(start, start + 16))]
        labels.extend(targets[targets != -100].tolist())
    assert labels == list(range(1, total + 1))
    assert stream.tolist() == list(range(total + 1))


def test_real_book_pass_and_separate_validation_with_one_download(lab, mirror, monkeypatch):
    pipe = lab.pipe
    examples, exams = [], []
    step, evaluate = pipe.train_step, pipe._evaluate

    def observe(inputs, labels, **opts):
        examples.extend(labels[labels != -100].tolist())
        return step(inputs, labels, **opts)

    def measure(state, windows):
        pairs = list(windows())
        exams.append(torch.cat([y[0] for _, y in pairs]).tolist())
        return evaluate(state, lambda: iter(pairs))

    monkeypatch.setattr(pipe, "train_step", observe)
    monkeypatch.setattr(pipe, "_evaluate", measure)
    first = read(lab)
    total = first["reading"]["total"]
    steps = math.ceil(total / pipe.config.context_length)
    assert first["provenance"]["start"] == 0 and first["reading"]["position"] == 16
    end = read(lab, steps=steps - 1)
    assert end["reading"]["position"] == total and end["reading"]["attempted"] == steps
    assert end["reading"]["accepted"] == pipe.state["generation"]
    assert mirror.fetch.call_count == 1
    manifest, training, validation = json.loads(query(lab, "SELECT payload FROM cache WHERE id=123")[0][0])
    assert examples == pipe.tokenizer.encode_documents(training)[1:]
    heldout = pipe.tokenizer.encode_documents(validation)[1:]
    assert exams[-3] == heldout and len(exams) == 2 * steps + 1
    assert all(x == exams[0] for x in exams[:-3] + exams[-2:]) and exams[0] != heldout
    assert query(lab, "SELECT id, targets FROM book_review") == [(123, len(heldout))]
    assert query(lab, "SELECT attempts FROM editions WHERE id=123") == [(steps,)]
    assert read(lab)["provenance"]["book"]["source_id"] == "pg-book-124"
    assert mirror.fetch.call_count == 2
    assert not any(doc in json.dumps(lab.events) for doc in training + validation)


def test_rate_and_rejected_windows_survive_reopen_without_changing_model(lab, mirror, monkeypatch):
    original = lab.pipe.tip
    shards = durable(lab.pipe.worker)
    monkeypatch.setattr(lab.pipe, "_evaluate", Mock(side_effect=[5., 5.2] * 3))
    result = read(lab, steps=3)
    assert not result["accepted"] and result["reading"]["position"] == 48
    assert result["lr"] == .001 and result["reading"]["lr"] == .0005
    assert result["reading"]["accepted"] == 0 and lab.pipe.tip == original
    assert durable(lab.pipe.worker) == shards
    assert not lab.pipe.worker.trials
    lab.pipe = Pipeline(lab.pipe.root, lab.key, lab.pipe.worker)
    lab.pipe.restore()
    monkeypatch.setattr(lab.pipe, "_evaluate", Mock(side_effect=[5., 4.9, 4.9, 4.8]))
    fourth = read(lab)
    assert fourth["provenance"]["start"] == 48 and fourth["lr"] == .0005
    fifth = read(lab)
    assert fifth["reading"]["lr"] == .000625 and fifth["reading"]["accepted"] == 2
    assert lab.pipe._event(lab.pipe.tip)["evidence"]["lr"] == .0005
    assert query(lab, "SELECT attempts FROM editions") == [(5,)]


def test_rate_bounds_and_isolated_changes():
    rate, streak = .001, 0
    for _ in range(120):
        rate, streak = adjust(rate, streak, False, .01)
    assert rate == 1.e-5
    for _ in range(120):
        rate, streak = adjust(rate, streak, True, .01)
    assert rate == .01
    for outcome in [False, True] * 20:
        rate, streak = adjust(rate, streak, outcome, .01)
    assert rate == .01
    assert adjust(1.e-6, -2, False, 1.e-6) == (1.e-6, 0)


def test_replay_keeps_one_receipt_per_book_after_many_accepted_windows(lab, mirror, monkeypatch):
    scores = [value for i in range(5) for value in (5.0 - i / 10, 5.0 - (i + 1) / 10)]
    monkeypatch.setattr(lab.pipe, "_evaluate", Mock(side_effect=scores))
    result = read(lab, steps=5)
    assert result["generation"] == 5
    history = _pin(lab.pipe, result["provenance"]["evaluation"], lab.cancel)
    assert len(history) == 1 and history[0]["body"]["book"] == result["provenance"]["book"]
    assert history[0]["author"] == lab.pipe.owner


@pytest.mark.parametrize("phase", ["before", "after"])
def test_cancelled_window_is_retried_without_advancing_or_changing_rate(lab, mirror, phase):
    first = read(lab)
    def stop(event):
        if event.get("phase") == phase:
            lab.cancel.set()
    with pytest.raises(InterruptedError):
        read(lab, report=stop)
    assert query(lab, "SELECT attempted,position FROM book_coverage") == [(1, 16)]
    lab.cancel.clear()
    resumed = read(lab)
    assert resumed["provenance"]["start"] == 16 and resumed["lr"] == first["reading"]["lr"]
    assert resumed["reading"]["attempted"] == 2 and mirror.fetch.call_count == 1
    assert not query(lab, "SELECT * FROM book_pending")


def test_crash_after_signed_selection_recovers_one_step_once(lab, mirror, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(lab.pipe, "_evaluate", Mock(side_effect=[5., 4.9]))
        patch.setattr(ReadingProgress, "finish", Mock(side_effect=OSError("power loss")))
        with pytest.raises(OSError, match="power loss"):
            read(lab)
    assert lab.pipe.state["generation"] == 1
    assert query(lab, "SELECT position FROM book_coverage") == [(0,)]
    assert query(lab, "SELECT attempts FROM editions") == [(0,)]
    lab.pipe = Pipeline(lab.pipe.root, lab.key, lab.pipe.worker)
    lab.pipe.restore()
    parent = lab.pipe.tip
    monkeypatch.setattr(lab.pipe, "_evaluate", Mock(side_effect=[4.9, 5.] * 2))
    for position in (16, 32):
        result = read(lab)
        assert result["provenance"]["start"] == position and result["reading"]["accepted"] == 1
        assert lab.pipe.tip == parent
    assert query(lab, "SELECT attempts FROM editions") == [(3,)]
    assert query(lab, "SELECT value FROM progress WHERE name='rounds'") == [(3,)]
    assert not query(lab, "SELECT * FROM book_pending")


def test_shared_reopen_preserves_previously_trained_generation_and_book_receipt(sessions, mirror, tmp_path):
    a, b = sessions[:2]
    online(a, b)
    assert a.train_once(tmp_path / "lesson")["accepted"]
    online(a, b)
    tip, gen = a.pipe.tip, a.pipe.state["generation"]
    previous = a.pipe.journal.raw(tip)
    weights = durable(a.worker)
    def learn(pool):
        return train(pool.pipe, pool.identity, pool.evaluation, discover_books=True,
                     cancel=Event(), report=lambda event: None)
    one = learn(a)
    assert one["generation"] == gen + int(one["accepted"])
    assert previous == a.pipe.journal.raw(tip) and weights.items() <= durable(a.worker).items()
    assert a.pipe.journal.verify(a.pipe.tip)["generation"] == one["generation"]
    online(a, b)
    assert b.pipe.tip == a.pipe.tip
    reopened = restart(a)
    try:
        online(reopened, b)
        two = learn(reopened)
        assert two["provenance"]["start"] == one["reading"]["position"]
        assert two["provenance"]["book"] == one["provenance"]["book"]
        assert two["generation"] == one["generation"] + int(two["accepted"])
        online(reopened, b)
        assert b.pipe.tip == reopened.pipe.tip
        assert mirror.fetch.call_count == 1
    finally:
        reopened.close()


def test_no_arbitrary_offset_can_skip_a_book(lab, mirror):
    with pytest.raises(ValueError, match="saved reading position"):
        read(lab, start_offset=1)
    mirror.index.assert_not_called()
