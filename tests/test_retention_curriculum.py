"""Network hints only change the choice of fresh, consented training material."""
from collections import Counter
from contextlib import closing
import sqlite3

import pytest

from test_book_discovery import mirror
from test_mixed_study import mixed, rows
from test_parallel_learning import lab, run
from test_parallel_pool import restart, sessions
from velveteen.book_queue import BookQueue
from velveteen.study_guard import StudyGuard
from velveteen.study_material import SUBJECTS
from velveteen.study_progress import StudyProgress


def hints(pool, *topics):
    p = pool.pipe
    p.study_guard = StudyGuard.open(p, p.journal.evaluation, enable=True)
    p.study_guard.recovery_topics = topics


def test_priority_rotates_without_displacing_books_or_skipping_other_subjects(sessions, mirror):
    a = sessions[0]
    events = []
    hints(a, "science", "literature", "mathematics")
    mixed(a, 9, report=events.append)
    again = restart(a)
    try:
        hints(again, "science", "literature", "mathematics")
        mixed(again, 15, report=events.append)
        done = [e for e in events if e["status"] == "completed"]
        topics = [e["study"]["subject"] for e in done[::2]]
        assert topics[::2][:3] == ["science", "mathematics", "science"]
        assert Counter(topics) == Counter(SUBJECTS) + Counter(science=3, mathematics=3)
        assert all("reading" in e for e in done[1::2])
        assert sum(r[0] for r in rows(again.pipe, "SELECT attempted FROM book_coverage")) == 12
        assert rows(again.pipe, "SELECT SUM(attempts) FROM study_position") == [(12,)]
        again.pipe.study_guard.recovery_topics = ()
        assert mixed(again)["study"]["subject"] == SUBJECTS[0]
    finally:
        again.close()


def test_literature_alone_uses_extra_fresh_book_windows(sessions, mirror):
    a = sessions[0]
    hints(a, "literature")
    events = []
    mixed(a, 6, report=events.append)
    done = [e for e in events if e["status"] == "completed"]
    assert [i for i, e in enumerate(done) if "study" in e] == [0, 3, 5]
    assert [e["reading"]["position"] for e in done if "reading" in e] == [
        i * a.pipe.config.context_length for i in range(1, 4)]


def test_priority_during_mirror_outage_requires_mixed_consent(lab, mirror, monkeypatch):
    # Open a local study baseline before delivering a scheduling hint.
    run(lab, dataset=None, discover_books=True, mixed_curriculum=True)
    lab.pipe.study_guard.recovery_topics = ("science",)
    assert "reading" in run(lab, dataset=None, discover_books=True)
    monkeypatch.setattr(BookQueue, "acquire", lambda *args: (None, 60))
    run(lab, dataset=None, discover_books=True, mixed_curriculum=True, steps=11)
    topics = [e["study"]["subject"] for e in lab.events if e["status"] == "completed" and "study" in e]
    assert len(topics) == 12 and set(topics) == set(SUBJECTS) and topics.count("science") == 6


def test_restart_commits_signed_out_of_turn_lesson_after_hints_disappear(sessions, mirror, monkeypatch):
    a = sessions[0]

    def crash(*args, **kwargs):
        raise InterruptedError

    with monkeypatch.context() as m:
        hints(a, "science")
        m.setattr(a.pipe, "_evaluate", lambda state, windows: 3.9 if "_trial" in state else 4.)
        m.setattr(StudyGuard, "accepts", lambda *args: True)
        m.setattr(StudyProgress, "finish", crash)
        with pytest.raises(InterruptedError):
            mixed(a)
    assert rows(a.pipe, "SELECT topic FROM study_pending") == [("science",)]
    again = restart(a)
    try:
        # Keep the mock parent score fixed while checking cursor recovery.
        monkeypatch.setattr(again.pipe, "_evaluate", lambda state, windows: 3.9)
        assert "reading" in mixed(again)
        assert rows(again.pipe, "SELECT subject,attempts,accepted FROM study_position") == [("science", 1, 1)]
        assert rows(again.pipe, "SELECT * FROM study_pending") == []
        assert mixed(again)["study"]["position"] == 2 * a.pipe.config.context_length
    finally:
        again.close()


@pytest.mark.parametrize("topic", ["unknown", "mathematics"])
def test_changed_pending_topic_cannot_consume_a_different_cursor(sessions, monkeypatch, topic):
    a = sessions[0]
    hints(a, "science")

    def interrupt(*args, **kwargs):
        raise InterruptedError

    monkeypatch.setattr(a.pipe, "train_step", interrupt)
    with pytest.raises(InterruptedError):
        mixed(a)
    a.pipe.study_guard.recovery_topics = ()
    with closing(sqlite3.connect(a.pipe.root / "books.sqlite3")) as db, db:
        db.execute("UPDATE study_pending SET topic=?", (topic,))
    with pytest.raises(ValueError, match="invalid pending study subject|unresolved study attempt"):
        mixed(a)
    assert rows(a.pipe, "SELECT * FROM study_position") == []
    assert rows(a.pipe, "SELECT topic FROM study_pending") == [(topic,)]


def test_first_lesson_reselects_after_sync_before_any_cursor_transaction(sessions, mirror):
    a = sessions[0]
    hints(a)
    attempts = []
    def sync(event):
        if event["status"] == "training":
            attempts.append(event["study"]["subject"])
            a.pipe.study_guard.recovery_topics = ("science",)
    result = mixed(a, report=sync)
    assert attempts == [SUBJECTS[0], "science"]
    assert result["study"]["subject"] == "science"
    assert rows(a.pipe, "SELECT subject,attempts FROM study_position") == [("science", 1)]
    assert rows(a.pipe, "SELECT * FROM study_pending") == []
