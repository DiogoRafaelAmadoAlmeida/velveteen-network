"""Only readers on the selected revision participate in new lessons."""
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
    a._probe([])
    waited = []

    def wait(seconds):
        assert seconds == 3 and a.job["progress"]["status"] == "catchup"
        assert a.job["study"]["position"] == 0 and a.pipe.tip == parent
        assert len(waited) < 5
        assert a.job["progress"]["behind"] == 1
        waited.append(a.job["progress"]["remaining"])
        clock[0] += seconds
        a._probe([])  # Existing heartbeat renews leases during the grace period.
        return False

    monkeypatch.setattr(a.cancel, "wait", wait)
    train = parallel_pool.train

    def one(*args, **kw):
        kw["steps"] = 1
        return train(*args, **kw)

    monkeypatch.setattr(parallel_pool, "train", one)
    a._learn("test")
    assert waited == [12, 9, 6, 3] and a.job["status"] == "completed"
    assert a.job["study"]["position"] == a.pipe.config.context_length
    assert a.status()["reader_activity"]["attempts"] == 1
    assert not a.status()["synced"]
    assert all(row["generation"] == 0 for row in a.status()["reader_activity"]["peers"])
    assert b.status()["reader_activity"]["attempts"] == 0 and b.pipe.tip != a.pipe.tip
    assert a.pipe.tip == parent or a.pipe.state["previous"] == parent
    b.job = dict(status="idle")
    online(a, b, c)
    assert all(p.pipe.tip == a.pipe.tip and p.status()["synced"] for p in sessions)


def test_rejection_reuses_grace_but_new_head_and_membership_restart_it(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    clock = [1000.]
    monkeypatch.setattr(parallel_pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    online(a, b)
    lesson = tmp_path / "lesson"
    assert a.train_once(lesson, lr=.001)["accepted"]
    a.job = dict(status="running")
    b.job = dict(status="running")
    a._probe([])

    def wait(seconds):
        assert a.job["progress"]["status"] == "catchup" and clock[0] < 1080
        clock[0] += seconds

    monkeypatch.setattr(a.cancel, "wait", wait)
    a._before_lesson({})
    assert clock[0] == 1012
    a._probe([content(b"unreachable profile")])
    # No floating point update survives at this learning rate.
    assert not a.train_once(lesson, lr=1e-30)["accepted"]
    a._attempts += 1
    a._before_lesson({})
    assert clock[0] == 1012
    # Even a transient peer change between lessons invalidates the delay.
    a._remember(b.pipe.owner, dict(b._hello(), reader=False))
    a._before_lesson({})
    assert clock[0] == 1024
    assert a.train_once(lesson, lr=.001)["accepted"]
    a._before_lesson({})
    assert clock[0] == 1024  # established lag no longer incurs a new 24-second wait
    assert not a.status()["synced"]
    assert a.status()["catching_up"] == 1 and not a.status()["backed_up"]
    assert a._catchup() is None


def test_late_announcement_or_lease_expiry_blocks_earned_continuation(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    clock = [1000.]
    monkeypatch.setattr(parallel_pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    online(a, b)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    a._probe([])
    assert not a._sync(before_lesson=True)
    assert a._catchup()["remaining"] == 12
    clock[0] += 12
    assert a._catchup() is None
    b.call(a.pipe.owner, "announce", {"tip": b.pipe.tip}, b.pipe.journal.raw(b.pipe.tip))
    assert a._catchup() == {"status": "synchronizing"}
    assert not a._sync(before_lesson=True) and not a._lag_view
    assert not a._sync(before_lesson=True) and a._catchup()["remaining"] == 12
    clock[0] += parallel_pool.LEASE_SECONDS + 1
    a._remember(b.pipe.owner, b._hello())
    assert a._catchup()["remaining"] == 12


def test_other_eligible_reader_keeps_its_turn_under_lag(sessions, tmp_path, monkeypatch):
    a, b, c = sessions
    online(a, b, c)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    b._sync()
    assert b.pipe.tip == a.pipe.tip != c.pipe.tip
    monkeypatch.setattr(parallel_pool, "CATCHUP_SECONDS", 0)
    for p in sessions:
        p.job = dict(status="running")
    first, second = sorted([a, b], key=lambda p: p.pipe.owner)
    for p in (first, second):
        p._probe([])
        assert not p._sync(before_lesson=True)
    assert first._catchup() is None and second._catchup() == {"status": "turn"}
    first._attempts += 1
    first._probe([])
    assert first._catchup() == {"status": "turn"} and second._catchup() is None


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
    a._progress = (a.model["generation"] + 1, other)
    assert a._ancestor_view(current) is None
    a.cancel.set()
    with pytest.raises(InterruptedError):
        a._before_lesson({})


def test_even_a_long_wait_cannot_authorize_a_competing_branch(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    for p, rate in ((a, .001), (b, .01)):
        online(p)
        assert p.train_once(tmp_path / "lesson", lr=rate)["accepted"]
    # Keep the partition through the second update. Otherwise train_once
    # discovers B, selects its lower-loss branch and B is an actual ancestor.
    online(a)
    parent = a.pipe.tip
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    assert a.pipe.state["previous"] == parent != b.pipe.tip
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


def test_long_lag_never_calls_slow_worker_and_rejoins_after_verification(sessions, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    a, b, slow = sessions
    online(a, b, slow)
    start = slow.pipe.tip
    lesson = tmp_path / "lesson"
    assert a.train_once(lesson, lr=.001)["accepted"]
    b.refresh(b.wire.refresh())
    assert a.members()[b.pipe.owner]["tip"] == a.pipe.tip
    a.refresh(a.wire.refresh())
    assert a.pipe.tip == b.pipe.tip != start
    assert a.status()["catching_up"] == 1
    assert a.status()["backed_up"] and not a.status()["synced"]
    assert set(a.model["assigned_bytes"]) == {a.pipe.owner, b.pipe.owner}
    # A worker on an earlier release can still help without taking an
    # impossible reader turn while its own old scheduler is blocked.
    b.job = {"status": "running"}
    hello = b._hello
    monkeypatch.setattr(b, "_hello", lambda: {k: v for k, v in hello().items() if k != "async_catchup"})
    a.job = {"status": "running"}

    def no_wait(_):
        pytest.fail(f"unexpected wait at {a.model['generation']}: {a.job['progress']} {a.warning}")

    monkeypatch.setattr(a.cancel, "wait", no_wait)
    with monkeypatch.context() as patch:
        for reader in (a, b):
            def without_slow(peer, op, *args, send=reader.wire.call, **kwargs):
                assert peer != slow.pipe.owner, op
                return send(peer, op, *args, **kwargs)
            patch.setattr(reader.wire, "call", without_slow)
        for generation in range(2, 18):
            a._before_lesson({"status": "training"})
            # Call the same transaction used by the automatic reader without
            # invoking the manual helper's full discovery pass.
            parallel_pool.train(a.pipe, a.identity, a.evaluation, dataset=lesson, steps=1,
                                lr=.001, cancel=a.cancel, report=lambda _: None)
            a._snapshot()
            assert a.model["generation"] == generation
            b._probe([], lesson=True)
            b._sync()
            assert a.pipe.tip == b.pipe.tip
            b._probe([], lesson=True)  # advertise verified selection to A
            a._probe([], lesson=True)
        assert any(op == "shared/backward" for op, _, _ in a.wire.calls)
    assert slow.pipe.tip == start and slow.status()["model"]["generation"] == 0
    a._before_lesson({})
    assert a.status()["catching_up"] == 1 and not a.status()["synced"]
    tip = a.pipe.tip
    # The receiver stalls in its own independent check while the other
    # computers can still take a fully scored distributed step.
    checking, resume = Event(), Event()
    measure = slow.pipe._measure
    def delayed(state):
        if state["generation"] == 17:
            checking.set()
            assert resume.wait(30)
        return measure(state)
    monkeypatch.setattr(slow.pipe, "_measure", delayed)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(slow.refresh, slow.wire.refresh())
        try:
            assert checking.wait(30) and slow.pipe.tip == start
            a._probe([])
            peers = a.status()["reader_activity"]["peers"]
            assert any(row["catchup_status"] == "checking" for row in peers)
            a._before_lesson({})
            step = a.train_once(lesson, lr=.001)
            assert step["accepted"] and a.pipe.state["previous"] == tip
            assert slow.pipe.tip == start
        finally:
            resume.set()
        future.result(timeout=30)
    assert slow.pipe.tip == tip
    online(a, b, slow)
    assert a.pipe.tip == b.pipe.tip == slow.pipe.tip
    for p in sessions:
        assert p.status()["network_generation"] == 18
        assert p.status()["synced"] and p.status()["backed_up"]
        assert not p.status()["catching_up"] and slow.pipe.owner in p.model["assigned_bytes"]
        assert p.pipe.journal.verify(p.pipe.tip)["generation"] == 18


def test_declined_peer_reports_reason_but_never_skips_its_checks(sessions, tmp_path, monkeypatch):
    from velveteen.study_guard import StudyGuard

    a, b, slow = sessions
    online(a, b, slow)
    parent = slow.pipe.tip
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    b.refresh(b.wire.refresh())
    guard = slow.pipe.study_guard = StudyGuard.for_measurement(slow.pipe)
    guard.limits = {name: 0. for name in guard.items}
    measure = slow.pipe._measure

    def exam(state):
        if state["loss"] is not None:
            pytest.fail("the short checks have already ruled out this model")
        return measure(state)

    monkeypatch.setattr(slow.pipe, "_measure", exam)
    slow.refresh(slow.wire.refresh())
    assert slow.pipe.tip == parent and (parent, a.pipe.tip) in guard.declined
    assert "learning checks" in slow.warning
    a.refresh(a.wire.refresh())
    peer = next(p for p in a.status()["reader_activity"]["peers"] if p["catching_up"])
    assert peer["catchup_status"] == "declined" and peer["seen"]
    assert not a.status()["synced"] and a.status()["backed_up"]
    assert not slow._sync(before_lesson=True) and slow._lag_view is None
    # A cached rejection does not trigger a repeat download or a second score.
    slow.wire.calls.clear()
    slow.refresh(slow.wire.refresh())
    assert not any(op == "shared/read" for op, _, _ in slow.wire.calls)
    assert slow.pipe.tip == parent
    a._before_lesson({})
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    assert slow.pipe.tip == parent and not slow.status()["synced"]
    # A report about another tip must not apply to the latest revision.
    assert not any(p["catchup_status"] for p in a.status()["reader_activity"]["peers"])


def test_lagging_peer_is_not_a_replica_or_a_solo_cleanup_permission(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    a.refresh(a.wire.refresh())
    assert a.status()["peers"] == 2 and a.status()["catching_up"] == 1
    assert not a.status()["backed_up"] and not a.pipe._solo()
    assert set(a.model["assigned_bytes"]) == {a.pipe.owner}
    a.pipe.ready = False
    assert a._catchup() == {"status": "synchronizing"}
    a.pipe.ready = True
    btip = b.pipe.tip
    origin = a._lag_view
    a._remember(b.pipe.owner, dict(b._hello(), history_tip=content(b"unproved")))
    assert a._catchup() == {"status": "synchronizing"}
    assert not a._sync(before_lesson=True) and not a._lag_view
    assert a.status()["catching_up"] == 0 and b.pipe.tip == btip
    assert origin


def test_retry_keeps_old_selection_and_reports_only_known_status(sessions, tmp_path, monkeypatch):
    a, b, slow = sessions
    online(a, b, slow)
    parent = slow.pipe.tip
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    b.refresh(b.wire.refresh())
    with monkeypatch.context() as patch:
        def interrupted(state):
            raise TimeoutError("private failure")

        patch.setattr(slow.pipe, "_measure", interrupted)
        slow.refresh(slow.wire.refresh())
        assert slow.pipe.tip == parent and slow.pending
        assert set(slow.pipe.capacities) == {slow.pipe.owner}
        a.refresh(a.wire.refresh())
        peer = next(row for row in a.status()["reader_activity"]["peers"] if row["catching_up"])
        assert peer["catchup_status"] == "retry"
        a._remember(slow.pipe.owner, dict(slow._hello(), catchup_status="private failure"))
        assert all(row["catchup_status"] is None for row in a.status()["reader_activity"]["peers"])
        # A heartbeat waiting for a slow response cannot hold the lesson lock.
        with a.probing:
            a._before_lesson({"status": "training"})
    slow.refresh(slow.wire.refresh())
    assert slow.pipe.tip == a.pipe.tip and not slow.pending
    assert a.members()[slow.pipe.owner]["tip"] == a.pipe.tip
    assert "catchup_status" not in slow._hello()


def test_excluded_holder_can_only_supply_the_exact_missing_bytes(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    a.pipe.discover()
    assert set(a.pipe.capacities) == {a.pipe.owner}
    digest = a.pipe.state["digests"][1]
    original = b.worker.read(a.pipe.space, digest)
    a.worker._path(a.pipe.space, digest).unlink()
    with monkeypatch.context() as patch:
        patch.setattr(a.wire, "call", lambda *args, **kw: ({"digest": digest}, b"wrong bytes"))
        with pytest.raises(RuntimeError, match="unavailable"):
            a.pipe._read(1, digest, [])
    assert a.pipe._read(1, digest, []) == original
    assert set(a.pipe.capacities) == {a.pipe.owner} and b.pipe.tip != a.pipe.tip
