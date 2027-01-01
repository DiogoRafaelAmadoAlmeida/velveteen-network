"""Private desktop telemetry must never affect model selection or peer messages."""
from dataclasses import replace
import json
from threading import Event

import pytest

from test_book_discovery import mirror
from test_parallel_pool import sessions, restart, online
from velveteen import learning_health as health, parallel_learning
from velveteen.parallel_learning import train


def summary(pool):
    return pool.status()["learning_health"]


def test_rejections_cost_time_and_plateau_requires_consecutive_full_periods():
    period = health.Period()
    assert period.report()["per_hour"] is None
    for _ in range(999):
        period = period.add(dict(accepted=False, before=5., after=4.), 1.)
    assert period.gain == 0 and period.report()["per_hour"] == 0
    period = period.add(dict(accepted=True, before=4., after=3.9996), 801.)
    assert period.accepted == 1 and period.attempts == 1000
    assert period.report()["per_hour"] == pytest.approx(.0008)
    assert period.report()["per_thousand"] == pytest.approx(.0004)
    empty = health.Period()
    fast = replace(period, gain=health.MIN_GAIN)
    for count, state in enumerate(["collecting", "slow", "slow", "possible_plateau"]):
        assert health.assessment([period] * count, empty)["status"] == state
    assert health.assessment([period, fast, period], empty)["consecutive"] == 1
    assert health.assessment([period] * 3 + [fast], empty)["status"] == "improving"
    assert health.assessment([period] * 3, replace(fast, attempts=8))["status"] == "recovering"


def test_measured_steps_survive_restart_and_status_polling_needs_no_io(sessions, tmp_path, monkeypatch):
    a = sessions[0]
    assert summary(a)["loss"] is None and summary(a)["series"] == []
    clock = iter([100., 110., 5000., 5020.])
    monkeypatch.setattr(parallel_learning, "monotonic", lambda: next(clock))
    win = a.train_once(tmp_path / "lesson", lr=.001)
    assert win["accepted"]
    lost = a.train_once(tmp_path / "lesson", lr=1e-80)
    assert not lost["accepted"]
    current = summary(a)
    row = current["active"]
    assert current["series"] == [win["before"], win["after"]]
    assert current["generation"] == 1 and current["loss"] == win["after"]
    assert row["attempts"] == 2 and row["accepted"] == 1
    assert row["seconds"] == 30 and row["gain"] == win["before"] - win["after"]
    assert row["per_hour"] == pytest.approx(row["gain"] * 120)
    assert current["retention"] is None
    assert "learning_health" not in a._hello()
    assert "seconds" not in a.pipe.journal.read(a.pipe.tip)["evidence"]
    a.close()
    again = restart(a)
    try:
        monkeypatch.setattr(again.pipe.journal, "read", lambda *_: pytest.fail("poll replayed journal"))
        assert summary(again) == current
        assert summary(again) == current
    finally:
        again.close()


def test_health_uses_only_selected_retention_scores_and_ignores_cancelled_attempts(sessions, mirror):
    a = sessions[0]
    stop = Event()

    def cancel(event):
        if event["status"] == "training":
            stop.set()

    def run(report):
        return train(a.pipe, a.identity, a.evaluation, discover_books=True, mixed_curriculum=True,
                     steps=1, cancel=stop, report=report)

    with pytest.raises(InterruptedError):
        run(cancel)
    assert summary(a)["active"]["attempts"] == 0
    stop.clear()
    run(lambda _: None)
    a._snapshot()
    view = summary(a)
    assert view["active"]["attempts"] == 1
    assert len(view["retention"]) == 7 and all(c["passed"] for c in view["retention"])
    guard = a.pipe.study_guard
    assert sorted(c["loss"] for c in view["retention"]) == sorted(guard.measure(a.pipe, a.pipe.state).values())
    assert guard.selected_scores(dict(digests=["unselected"])) is None
    a.close()
    again = restart(a)
    try:
        assert summary(again)["retention"] == view["retention"]
    finally:
        again.close()


def test_peer_adoption_and_growth_do_not_count_as_local_progress(sessions, tmp_path):
    a, b, _ = sessions
    for _ in range(2):
        a.train_once(tmp_path / "lesson", lr=.001)
    assert summary(a)["active"]["accepted"] == 2
    online(a, b)
    for pool in (a, b):
        view = summary(pool)
        assert view["generation"] == 2 and view["revision"] == a.pipe.tip == b.pipe.tip
        assert view["active"]["attempts"] == 0 and view["active"]["per_hour"] is None
        assert not view["completed"] and view["plateau"]["status"] == "collecting"


@pytest.mark.parametrize("damage", ["truncated", "tampered", "link", "write_error"])
def test_untrusted_or_unwritable_metrics_cannot_stop_training(sessions, tmp_path, monkeypatch, damage):
    a = sessions[0]
    a.train_once(tmp_path / "lesson", lr=.001)
    file = a.pipe.health.path
    tip = a.pipe.tip
    a.close()
    if damage == "truncated":
        file.write_text("{")
    elif damage == "tampered":
        saved = json.loads(file.read_text())
        saved["body"]["active"]["attempts"] = 500
        file.write_text(json.dumps(saved))
    elif damage == "link":
        file.unlink()
        file.symlink_to(a.identity)
    else:
        def fail(*args):
            raise OSError("no space")
        monkeypatch.setattr(health, "_durable_json", fail)
    identity = a.identity.read_bytes()
    again = restart(a)
    try:
        assert again.pipe.tip == tip
        restored = int(damage == "write_error")
        assert summary(again)["active"]["attempts"] == restored
        assert again.train_once(tmp_path / "lesson", lr=.001)["accepted"]
        assert again.pipe.journal.verify(again.pipe.tip)["generation"] == 2
        assert summary(again)["active"]["attempts"] == restored + 1
        assert summary(again)["unsaved"] == (damage in ("link", "write_error"))
        assert a.identity.read_bytes() == identity
    finally:
        again.close()


def test_bounded_history_window_rollover_and_restart(sessions, tmp_path, monkeypatch):
    a = sessions[0]
    monkeypatch.setattr(health, "WINDOW", 2)
    monkeypatch.setattr(health, "HISTORY", 3)
    for _ in range(9):
        a.train_once(tmp_path / "lesson", lr=1e-80)
    view = summary(a)
    assert len(view["completed"]) == 3 and view["active"]["attempts"] == 1
    assert view["plateau"]["status"] == "possible_plateau"
    assert all(row["attempts"] == 2 and row["gain"] == 0 for row in view["completed"])
    a.close()
    again = restart(a)
    try:
        assert summary(again) == view
    finally:
        again.close()


def test_legacy_history_never_manufactures_timing_or_acceptance_rates(sessions, tmp_path):
    a = sessions[0]
    del a.pipe.health  # Reproduce an earlier reader with no measurements.
    steps = [train(a.pipe, a.identity, a.evaluation, dataset=tmp_path / "lesson", steps=1,
                   lr=.001, start_offset=0, cancel=Event(), report=lambda _: None) for _ in range(2)]
    assert all(step["accepted"] for step in steps)
    a.close()
    again = restart(a)
    try:
        view = summary(again)
        assert view["series"] == [steps[0]["before"], steps[0]["after"], steps[1]["after"]]
        assert view["active"]["attempts"] == 0 and view["active"]["per_hour"] is None
        assert view["plateau"]["status"] == "collecting"
        assert not again.pipe.health.path.exists()
    finally:
        again.close()


def test_signed_stats_from_another_computer_are_ignored_even_at_the_same_seed(sessions, tmp_path):
    a, b, _ = sessions
    a.train_once(tmp_path / "lesson", lr=1e-80)
    assert summary(a)["active"]["attempts"] == 1 and a.pipe.tip == b.pipe.tip
    b.close()
    b.pipe.health.path.write_bytes(a.pipe.health.path.read_bytes())
    again = restart(b)
    try:
        assert summary(again)["active"]["attempts"] == 0
    finally:
        again.close()
