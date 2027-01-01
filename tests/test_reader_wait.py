"""A lagging reader can help compute without advancing its own cursor."""
from threading import Event
from types import SimpleNamespace

import pytest

from test_book_discovery import mirror
from test_parallel_pool import online, sessions
from velveteen import parallel_pool
from velveteen.parallel_worker import content


def test_stable_ancestor_wait_allows_one_measured_lesson_and_real_cursor(sessions, tmp_path, mirror, monkeypatch):
    a, b, c = sessions
    clock = [1000.]
    monkeypatch.setattr(parallel_pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    online(a, b, c)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    parent = a.pipe.tip
    assert b.pipe.tip == c.pipe.tip != parent
    assert sum(p.status()["reader_activity"]["peer_blocks"] for p in (b, c)) > 0
    b.job = dict(status="running")
    a.job = dict(id="test", status="running", mixed_curriculum=True)
    waited = []

    def wait(seconds):
        assert seconds == 3 and a.job["progress"]["status"] == "catchup"
        assert a.job["study"]["position"] == 0 and a.pipe.tip == parent
        assert len(waited) < 3
        waited.append(seconds)
        clock[0] += 60
        a._probe([])  # Existing heartbeat renews leases during the grace period.
        return False

    monkeypatch.setattr(a.cancel, "wait", wait)
    train = parallel_pool.train

    def one(*args, **kw):
        kw["steps"] = 1
        return train(*args, **kw)

    monkeypatch.setattr(parallel_pool, "train", one)
    a._learn("test")
    assert len(waited) == 2 and a.job["status"] == "completed"
    assert a.job["study"]["position"] == a.pipe.config.context_length
    assert a.status()["reader_activity"]["attempts"] == 1
    assert not a.status()["synced"]
    assert all(row["generation"] == 0 for row in a.status()["reader_activity"]["peers"])
    assert b.status()["reader_activity"]["attempts"] == 0 and b.pipe.tip != a.pipe.tip
    assert a.pipe.tip == parent or a.pipe.state["previous"] == parent
    b.job = dict(status="idle")
    online(a, b, c)
    assert all(p.pipe.tip == a.pipe.tip and p.status()["synced"] for p in sessions)


def test_unverified_hint_or_parent_change_cannot_unlock_a_lesson(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    a._probe([])
    assert not a._sync(before_lesson=True)
    assert a._lag_view
    current = a.members()
    peer = b.pipe.owner
    other = content(b"unverified offer")
    assert a._ancestor_view({peer: dict(current[peer], history_tip=other)}) is None
    assert a._ancestor_view({peer: dict(current[peer], tip=other)}) is None
    monkeypatch.setattr(parallel_pool, "MAX_LEAD", 0)
    assert a._ancestor_view(current) is None
    a.cancel.set()
    with pytest.raises(InterruptedError):
        a._before_lesson({})


def test_even_a_long_wait_cannot_authorize_a_competing_branch(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    for p, rate in ((a, .001), (b, .01)):
        online(p)
        assert p.train_once(tmp_path / "lesson", lr=rate)["accepted"]
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    a.wire.instances[b.pipe.owner] = b
    a._probe(a.wire.refresh())
    parent = a.pipe.tip
    assert not a._sync(before_lesson=True) and a._lag_view is None
    monkeypatch.setattr(parallel_pool, "CATCHUP_SECONDS", 0)
    a.cancel = Event()
    monkeypatch.setattr(a.cancel, "wait", lambda seconds: a.cancel.set())
    with pytest.raises(InterruptedError):
        a._before_lesson({})
    assert a.pipe.tip == parent and a.job["progress"]["status"] == "synchronizing"
