"""Retention compares independently measured signed history, never peer scores."""
from types import SimpleNamespace

import pytest

from test_parallel_pool import sessions, online, restart
from velveteen import network_retention
from velveteen.network_retention import NetworkRetention
from velveteen.parallel_worker import content
from velveteen.study_guard import StudyGuard, TOLERANCE


def mixed(pool):
    p = pool.pipe
    p.study_guard = StudyGuard.open(p, p.journal.evaluation, enable=True)
    return p.study_guard


@pytest.mark.parametrize("legacy", [False, True])
def test_three_readers_repair_then_keep_strict_limits(sessions, tmp_path, monkeypatch, legacy):
    # Use controlled subject losses. Real SGD, full exam, placement, signatures,
    # announcements, refusal and every subsequent adoption run as usual.
    a, b, late = sessions
    online(a, b, late)
    levels = [4., 4.3, 4.1, 3.99, 4.2]

    def measure(self, pipe, state, cancel=None):
        scores = dict.fromkeys(self.items, 5.)
        scores["science"] = levels[state["generation"]]
        if state is pipe.state:
            self.cached = tuple(state["digests"]), scores
        return scores

    monkeypatch.setattr(StudyGuard, "measure", measure)
    original = mixed(late)
    anchor = late.pipe.tip
    saved = late.pipe.root / "study-baseline.json"
    baseline = saved.read_bytes()
    if legacy:
        monkeypatch.setattr(late.retention, "advertise", lambda *args: None)
    lesson = tmp_path / "lesson"
    assert a.train_once(lesson, lr=.001)["accepted"]
    b.refresh(b.wire.refresh())
    active = mixed(a)
    late.refresh(late.wire.refresh())
    assert late.pipe.tip == anchor
    assert late.status()["network_retention"]["state"] == "declined"
    assert late.status()["network_retention"]["subjects"] == ["Science"]
    hello = late._hello()
    assert hello["catchup_status"] == "declined"
    assert (hello.get("study_failed") is None) == legacy
    assert "limits" not in hello and "scores" not in hello
    a.refresh(a.wire.refresh())
    info = a.status()["network_retention"]
    assert info["estimated"] == legacy and info["state"] == "recovering"
    assert info["subjects"] == ["Science"] and info["revision"] == 0
    assert active.recovery_topics == ("science",)
    assert active.limits["science"] == 4.3 and active.network_limits["science"] == 4.
    for expected in [2, 3]:
        assert a.train_once(lesson, lr=.001)["accepted"]
        b.refresh(b.wire.refresh())
        late.refresh(late.wire.refresh())
        a.refresh(a.wire.refresh())
        assert a.pipe.state["generation"] == expected
        if expected == 2:
            assert late.pipe.tip == anchor and active.recovery_topics
    online(a, b, late)
    assert all(p.status()["synced"] and p.pipe.tip == a.pipe.tip for p in sessions)
    assert a.status()["network_retention"]["state"] == "protected"
    assert not active.recovery_topics
    # Another otherwise valid update would lock the third computer out again.
    selected = a.pipe.tip
    assert not a.train_once(lesson, lr=.001)["accepted"]
    assert a.pipe.tip == selected and saved.read_bytes() == baseline
    assert original.limits["science"] == 4.
    assert not any(p.worker.trials for p in sessions)
    # Once that lease ends the old network target cannot veto solo work.
    a.online.clear()
    a._sync()
    assert a.status()["network_retention"] is None and not active.network_limits


def test_verified_real_reference_survives_restart_and_missing_reference_recovers(sessions, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    guard, peer = mixed(a), mixed(b)
    expected = guard.limits.copy()
    # Do not let a peer offer a numeric threshold or inject a cached refusal.
    a._remember(b.pipe.owner, dict(b._hello(), limits={"science": 0.}, _retention=a.pipe.tip))
    assert "_retention" not in a.members()[b.pipe.owner]
    a._sync()
    assert guard.network_limits == expected
    assert a.status()["network_retention"]["state"] == "protected"
    p = restart(a)
    try:
        assert p.pipe.study_guard.baseline_tip == peer.baseline_tip
        assert p.pipe.study_guard.limits == expected
        assert not p.pipe.study_guard.network_limits
    finally:
        p.close()


def test_no_remote_veto_or_hints_from_unknown_history_or_unscored_reference(sessions, monkeypatch):
    a, b, c = sessions
    online(a, b, c)
    guard = mixed(a)
    n = NetworkRetention()
    tip = a.pipe.tip
    def hint(anchor):
        return dict(tip=tip, study_anchor=anchor, history_tip=tip, catchup_status="declined",
                    study_failed=["science"], limits={"literature": 0})
    invalid = hint(content(b"unknown model"))
    n.update(a.pipe, {"first": invalid}, {})
    assert not guard.network_limits and not guard.recovery_topics
    assert n.status["state"] == "waiting"
    valid = dict(tip=tip, study_anchor=tip)
    n.update(a.pipe, {"first": invalid, "second": valid}, {})
    assert n.status["peers"] == 1 and n.status["pending"] == 1
    assert guard.network_limits == guard.limits
    assert not guard.recovery_topics
    n.update(a.pipe, {"first": dict(valid, tip=content(b"fork"))}, {})
    assert n.status is None and not guard.network_limits
    n.update(a.pipe, {"first": dict(tip=tip, study_anchor=[])}, {})
    assert n.status is None


def test_missing_old_weights_allow_scoped_practice_only(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    old = a.pipe.tip
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    guard = mixed(a)
    clock = [1.]
    monkeypatch.setattr(network_retention, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    n = NetworkRetention()
    hint = dict(tip=old, study_anchor=old, history_tip=a.pipe.tip, catchup_status="declined",
                study_failed=["science"])
    with monkeypatch.context() as patch:
        def missing(*args):
            raise ValueError("old shard unavailable")
        patch.setattr(network_retention, "_measure", missing)
        n.update(a.pipe, {"b": hint}, {old: 0})
        assert guard.recovery_topics == ("science",) and not guard.network_limits
        assert n.status["state"] == "guidance"
    for change in (dict(study_failed=["unknown"]), dict(study_failed=[{}]), dict(history_tip=old)):
        n.update(a.pipe, {"b": dict(hint, **change)}, {old: 0})
        assert not guard.network_limits and not guard.recovery_topics
    clock[0] += 61
    n.update(a.pipe, {"b": hint}, {old: 0})
    assert guard.network_limits and n.status["state"] in ("protected", "recovering")


def test_joint_limits_and_stepwise_recovery_never_introduce_a_new_failure(sessions):
    a, _, _ = sessions
    guard = mixed(a)
    guard.network_limits = dict(science=1., mathematics=2., literature=1.)
    initial = dict(science=1.4, mathematics=2.2, literature=1.)
    for score, expected in [(dict(science=1.2), True), (dict(science=1.5), False),
                            (dict(science=1., literature=1.1), False),
                            (dict(science=1., literature=1. + TOLERANCE), True)]:
        assert guard.helps_recovery(initial, dict(initial, **score)) is expected
    assert not guard.helps_recovery(initial, initial)
    assert guard.helps_recovery(guard.network_limits, guard.network_limits)



def test_long_rejoin_reuses_only_proofs_on_the_same_local_history(monkeypatch):
    # Synthetic chain length, independent of how fast a real reader can train.
    chain = [content(f"revision {i}".encode()) for i in range(600)]
    bodies = {key: dict(previous=chain[i - 1] if i else None, generation=i, digests=[key])
              for i, key in enumerate(chain)}
    guard = SimpleNamespace(items={"science": None}, selected_scores=lambda _: {"science": 1.},
                            excess=StudyGuard.excess)
    p = SimpleNamespace(study_guard=guard, journal=SimpleNamespace(read=bodies.__getitem__),
                        state=bodies[chain[-1]], tip=chain[-1])
    n = NetworkRetention()
    n.observe(p.tip)
    row = n.remember(dict(tip=chain[1], history_tip=p.tip, catchup_status="declined"), None)
    monkeypatch.setattr(network_retention, "_measure", lambda pipe, body: {"science": 1.1})
    n.update(p, {"reader": row}, {chain[1]: 1})
    assert guard.network_limits == {"science": 1.1}
    joined = n.remember({"tip": p.tip}, row)
    n.update(p, {"reader": joined}, {})
    assert n.status["state"] == "protected" and n.remaining == 256
    assert guard.network_limits == {"science": 1.1}
    # A competitor at the very same height is not covered by the proof.
    p.tip = content(b"other branch")
    p.state = bodies[p.tip] = dict(previous=chain[0], generation=599, digests=[p.tip])
    n.update(p, {"reader": n.remember({"tip": p.tip}, joined)}, {})
    assert not guard.network_limits and n.status["state"] == "waiting"
    # New lease or old denial for an unrelated revision cannot reapply a hint.
    assert "_retention" not in n.remember(joined, None)
    assert "_retention" not in n.remember(dict(row, history_tip=chain[17]), None)


def test_combines_different_readers_and_removes_only_the_disconnected_target(sessions, tmp_path, monkeypatch):
    a, b, c = sessions
    online(a, b, c)
    first = a.pipe.tip
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    second = a.pipe.tip
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    guard = mixed(a)
    refs = {0: dict(guard.limits, science=0.1), 1: dict(guard.limits, mathematics=0.1)}
    monkeypatch.setattr(network_retention, "_measure", lambda pipe, body: refs[body["generation"]])
    n = NetworkRetention()
    rows = {k: dict(tip=a.pipe.tip, study_anchor=anchor) for k, anchor in enumerate([first, second])}
    n.update(a.pipe, rows, {})
    assert n.status["peers"] == 1 and n.status["pending"] == 1
    n.update(a.pipe, rows, {})
    assert n.status["peers"] == 2 and not n.status["pending"]
    assert set(guard.recovery_topics) == {"mathematics", "science"}
    n.update(a.pipe, {1: rows[1]}, {})
    assert guard.recovery_topics == ("mathematics",)
    assert guard.network_limits == refs[1]
    assert guard.limits["science"] > 0.1
