"""Local worker status and consent with deterministic clocks. No services or peer traffic."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from velveteen import learning, learning_control, open_training
from velveteen.learning_control import LearningControl, exclusive, read


@pytest.fixture
def worker(tmp_path, monkeypatch):
    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"active": {"model_id": "parent", "generation": 1}, "history": [{}]}))
    clock = SimpleNamespace(wall=path.stat().st_mtime, steady=100.0)
    clock.time = lambda: clock.wall
    clock.monotonic = lambda: clock.steady
    for module in (learning_control, learning, open_training):
        monkeypatch.setattr(module, "time", clock)
    control = LearningControl(path)
    policy = SimpleNamespace(members=set(), education=None, export=lambda: {"test": True})
    # Exercise the real consent, status and worker tick paths without a training model.
    w = object.__new__(learning.Learning)
    w.registry = SimpleNamespace(path=path, read=lambda: read(path))
    w.control, w.validator, w.dynamic, w.education = control, False, False, None
    w.root, w.cooldown, w.retry_after, w.rounds = tmp_path / "worker", 15, 0, 0
    w.stats, w.round_entries, w.recent_decisions, w.parent = {}, {}, {}, None
    with exclusive(control.owner):
        control.bind("local", policy)
        job = control.set(True, "local")
        yield SimpleNamespace(**locals())


def test_existing_registry_deadline_counts_down_at_read_time_without_touching_status(worker):
    r = worker
    r.w.tick(None, None)
    before = r.control.status_file.read_bytes()
    assert read(r.control.status_file)["next_round_at"] == r.path.stat().st_mtime + 15
    for elapsed, remaining in ((0, 15), (.75, 15), (10, 5), (14.75, 1), (15, 0), (17, 0)):
        r.clock.wall = r.path.stat().st_mtime + elapsed
        job = r.control.job()
        assert job["phase"] == "cooldown" and job["remaining_seconds"] == remaining
        assert job["message"] == "Cooling down" and "wait_reason" not in job
    assert r.control.status_file.read_bytes() == before


@pytest.mark.parametrize("reason", ["thermal limit", "memory limit"])
def test_resource_retries_keep_their_reason_and_existing_monotonic_schedule(worker, reason):
    r = worker
    r.w._tick = Mock(side_effect=InterruptedError(reason))
    r.w.tick(None, None)
    assert r.w.retry_after == r.clock.steady + 15
    assert read(r.control.status_file)["next_round_at"] == r.clock.wall + 15
    job = r.control.job()
    assert job["wait_reason"] == job["message"] == f"Cooling down after reaching the {reason}"
    assert job["remaining_seconds"] == 15
    r.clock.steady += 14.5
    r.clock.wall += 14.5
    r.w.tick(None, None)
    assert r.w._tick.call_count == 1 and r.control.job()["remaining_seconds"] == 1
    r.clock.steady += .5
    r.clock.wall += .5
    r.w._tick.side_effect = lambda *_: r.w._status("training")
    r.w.tick(None, None)
    assert r.w._tick.call_count == 2 and r.control.job()["phase"] == "training"
    assert "remaining_seconds" not in r.control.job() and "wait_reason" not in r.control.job()


def test_old_unknown_or_invalid_waits_never_invent_a_countdown(worker):
    r = worker
    r.w._status("cooldown")
    assert "remaining_seconds" not in r.control.job()
    for bad in (None, True, "15", -1, 0, float("inf"), float("nan"), 10**400):
        status = dict(status="cooldown", next_round_at=bad, session=r.job["id"], message="Cooling down")
        r.control.status_file.write_text(json.dumps(status))
        assert "remaining_seconds" not in r.control.job()
    for phase in ("collecting", "thermal", "interrupted", "waiting_for_validators", "reconnecting"):
        r.w._status(phase, next_round_at=r.clock.wall + 15, message="Waiting")
        assert "remaining_seconds" not in r.control.job() and "wait_reason" not in r.control.job()


def test_sync_stop_and_new_session_take_precedence_over_a_live_timer(worker):
    r = worker
    r.w._status("cooldown", next_round_at=r.clock.wall + 15, message="Cooling down after a memory limit")
    assert r.control.job()["remaining_seconds"] == 15
    sync = r.path.with_suffix(".sync-status.json")
    sync.write_text(json.dumps(dict(status="downloading", at=r.clock.wall + 1)))
    assert r.control.job()["phase"] == "awaiting_synchronization"
    assert "remaining_seconds" not in r.control.job()
    sync.unlink()
    with exclusive(r.control.work):
        stopped = r.control.set(False, "local", r.job["id"])
        assert stopped["phase"] == "stopping" and "remaining_seconds" not in stopped
    assert "remaining_seconds" not in r.control.job() and r.control.is_set()
    restarted = r.control.set(True, "local")
    assert restarted["id"] != r.job["id"] and restarted["phase"] == "awaiting_synchronization"
    assert "remaining_seconds" not in restarted and "wait_reason" not in restarted


def test_open_worker_announces_deadline_and_stop_still_interrupts_quarter_second_poll(worker, monkeypatch):
    r = worker
    registry = SimpleNamespace(checked_training_state=lambda: {"active": {"generation": 1}, "history": []})
    channel = SimpleNamespace(registry=registry, transfer=Mock(received=0), certified=lambda *_: False,
                              finalized=lambda _: ({"manifest": {}}, []))
    for name in ("offer", "contribute", "prune_approved"):
        monkeypatch.setattr(open_training, name, Mock(return_value=None))
    monkeypatch.setattr(open_training, "inherit", lambda *_: {"generation": 2, "education": {"count": 3}})
    start, observed = r.clock.wall, []

    def wait(seconds):
        assert seconds == .25
        status = read(r.control.status_file)
        assert status["status"] == "cooldown" and status["next_round_at"] == start + 15
        observed.append(r.control.job()["remaining_seconds"])
        r.clock.steady += seconds
        r.clock.wall += seconds
        if len(observed) == 5:
            r.control.set(False, "local", r.job["id"])

    r.clock.sleep = wait
    open_training.learn(channel, r.w)
    assert observed == [15, 15, 15, 15, 14]
    open_training.contribute.assert_called_once()
    assert r.control.job()["phase"] == "stopped" and "remaining_seconds" not in r.control.job()
