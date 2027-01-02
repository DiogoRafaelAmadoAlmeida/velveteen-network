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
    anchor = late.pipe.tip
    if legacy:
        monkeypatch.setattr(late.retention, "advertise", lambda *args: None)
    lesson = tmp_path / "lesson"
    assert a.train_once(lesson, lr=.001)["accepted"]
    b.refresh(b.wire.refresh())
    active = mixed(a)
    original = mixed(late)
    saved = late.pipe.root / "study-baseline.json"
    baseline = saved.read_bytes()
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
    # Only independently proved explicit references survive a short outage.
    now = network_retention.time.monotonic()
    monkeypatch.setattr(network_retention, "time", SimpleNamespace(monotonic=lambda: now))
    a.online.clear()
    a._sync()
    if not legacy:
        assert a.status()["network_retention"]["offline"] == 1
        assert active.network_limits == original.limits
    now += network_retention.GRACE_SECONDS + 1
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
    n.update(a.pipe, {"second": dict(valid, tip=content(b"fork"))}, {})
    assert n.status is None and not guard.network_limits
    n.update(a.pipe, {"second": dict(tip=tip, study_anchor=[])}, {})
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
            NetworkRetention().update(a.pipe, {"b": dict(hint, **change)}, {old: 0})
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
    assert n.status["offline"] == 1 and set(guard.recovery_topics) == {"mathematics", "science"}
    later = network_retention.time.monotonic() + network_retention.GRACE_SECONDS + 1
    monkeypatch.setattr(network_retention, "time", SimpleNamespace(monotonic=lambda: later))
    n.update(a.pipe, {1: rows[1]}, {})
    assert guard.recovery_topics == ("mathematics",)
    assert guard.network_limits == refs[1]
    assert guard.limits["science"] > 0.1


def test_revisiting_two_rejected_candidates_keeps_each_subject_list(sessions, tmp_path, monkeypatch):
    a, b, late = sessions
    online(a, b, late)
    guard = mixed(late)
    candidates = []
    subjects = ("science", "mathematics")
    for topic in subjects:
        assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
        b.refresh(b.wire.refresh())
        tip = a.pipe.tip
        body = late._history(tip, [a.pipe.owner])
        candidates.append((tip, body))
        scores = dict(guard.limits)
        scores[topic] += 2 * TOLERANCE
        monkeypatch.setattr(guard, "measure", lambda *args: scores)
        assert not late.pipe.adopt(tip, body)
        assert (late.pipe.tip, tip) in guard.declined
    for (tip, body), topic in zip(candidates, subjects, strict=True):
        assert not late.pipe.adopt(tip, body)
        late.retention.refusal(late.pipe, tip, body)
        assert late.retention.status["subjects"] == [topic.title()]
        row = dict(tip=late.pipe.tip, history_tip=tip, catchup_status="declined")
        late.retention.advertise(late.pipe, row)
        assert row["study_failed"] == [topic]


def test_advancing_head_keeps_verified_hints_during_recheck_and_outage(sessions, tmp_path, monkeypatch):
    a, _, _ = sessions
    old = a.pipe.tip
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    first = a.pipe.tip
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    guard = mixed(a)
    n = NetworkRetention()
    clock = [1.]
    monkeypatch.setattr(network_retention, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    def missing(*args):
        raise ValueError("unavailable")
    monkeypatch.setattr(network_retention, "_measure", missing)
    row = n.remember(dict(tip=old, study_anchor=old, history_tip=first,
                          catchup_status="declined", study_failed=["science"]), None)
    n.update(a.pipe, {"late": row}, {old: 0})
    assert guard.recovery_topics == ("science",) and not guard.network_limits
    checking = n.remember(dict(tip=old, study_anchor=old, history_tip=a.pipe.tip,
                               catchup_status="checking"), row)
    n.update(a.pipe, {"late": checking}, {old: 0})
    assert guard.recovery_topics == ("science",)
    n.update(a.pipe, {}, {})
    assert guard.recovery_topics == ("science",)
    assert n.status["offline"] == 1
    n.update(a.pipe, {"late": n.remember(checking, None)}, {old: 0})
    assert guard.recovery_topics == ("science",) and not n.status["offline"]
    clock[0] += 3600
    n.update(a.pipe, {}, {})
    assert not guard.recovery_topics and n.status is None


def test_fetch_one_missing_verified_layer_or_use_measured_selection(sessions, tmp_path, monkeypatch):
    a, late, _ = sessions
    online(a, late)
    # Simulate the old full-file stores on both participants, before this
    # upgrade could have saved a measurement of the missing revision.
    for p in (a, late):
        monkeypatch.setattr(p.cleanup, "advance", lambda *args, **kwargs: None)
    # Different baseline, selected revision and working head, as on a mature reader.
    anchor = a.pipe.tip
    expected = mixed(late).limits
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    online(a, late)
    selected = late.pipe.tip
    assert selected != anchor
    proxy = late.pipe.study_guard.measure(late.pipe, late.pipe.state)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    guard = mixed(a)
    digest = a.pipe.journal.read(anchor)["digests"][1]
    path = a.worker._path(a.pipe.space, digest)
    # Simulate a cold measurement cache and a missing stage in the disposable reader only.
    a.retention = NetworkRetention()
    path.rename(path.with_suffix(".missing"))
    a.wire.calls.clear()
    a._probe([])
    a._sync()
    assert a.status()["network_retention"]["state"] == "missing"
    assert not guard.network_limits
    assert not any(op == "shared/read" for op, _, _ in a.wire.calls)
    with monkeypatch.context() as patch:
        patch.setattr(a, "call", lambda *args, **kwargs: ({"digest": digest}, b"incorrect bytes"))
        a.retention.fetch(a)
    assert a.retention.received is None
    a._sync()
    assert a.status()["network_retention"]["estimated"]
    assert guard.network_limits == proxy and proxy != expected
    assert a.status()["reader_activity"]["peers"][0]["study_anchor"] == 0
    later = network_retention.time.monotonic() + 61
    monkeypatch.setattr(network_retention, "time", SimpleNamespace(monotonic=lambda: later))
    a.refresh(a.wire.refresh())
    a._sync()
    assert guard.network_limits == expected
    assert not a.status()["network_retention"]["estimated"]
    assert a.status()["reader_activity"]["peers"][0]["retention"] == "measured"
    assert not path.exists() and not a.retention.layers
    reads = [m for op, m, _ in a.wire.calls if op == "shared/read"]
    assert len(reads) == 1 and reads[0]["digest"] == digest


def test_long_proof_finishes_while_both_heads_move_and_rejects_foreign_reports(monkeypatch):
    chain = [content(f"step {i}".encode()) for i in range(906)]
    bodies = {key: dict(previous=chain[i - 1] if i else None, generation=i, digests=[key])
              for i, key in enumerate(chain)}
    guard = SimpleNamespace(items={"science": None}, selected_scores=lambda _: {"science": 1.},
                            excess=StudyGuard.excess)
    p = SimpleNamespace(study_guard=guard, journal=SimpleNamespace(read=bodies.__getitem__))
    n = NetworkRetention()
    monkeypatch.setattr(network_retention, "_measure", lambda pipe, body: {"science": .99})
    for i in range(4):
        p.tip = chain[900 + i]
        p.state = bodies[p.tip]
        peer = chain[550 + i]
        row = dict(tip=peer, study_anchor=chain[1], catchup_status="checking",
                   study_refusal=[content(b"unrelated"), ["science"]], history_tip=p.tip)
        n.update(p, {"reader": n.remember(row, None)}, {peer: 550 + i})
        if i < 2:
            assert n.status["state"] == "waiting" and not guard.network_limits
        else:
            assert n.status["state"] == "recovering" and guard.network_limits == {"science": .99}
        assert not n.status["practice"] and 0 <= n.remaining <= 256


def test_bounded_rejection_reasons_include_exam_only(sessions):
    a, *_ = sessions
    guard = mixed(a)
    parent = a.pipe.tip
    for i in range(33):
        guard.decline(parent, str(i), ("science",))
    guard.decline(parent, "exam")
    assert len(guard.declined) == 32 and (parent, "1") not in guard.declined
    a.retention.refusal(a.pipe, "exam", {"generation": 34})
    assert a.retention.status["reason"] == "exam" and not a.retention.status["subjects"]
    row = dict(tip=parent, history_tip=content(b"next"), catchup_status="checking")
    a.retention.advertise(a.pipe, row)
    assert "study_failed" not in row and "study_refusal" not in row


@pytest.mark.parametrize("gap,cleanup", [(1, False), (310, False), (310, True)])
def test_real_sgd_recovers_and_both_select_with_seven_original_checks(sessions, tmp_path, gap, cleanup):
    """No patched scores, journal entries or approvals. Small public synthetic fixture."""
    from velveteen.parallel_learning import train

    a, late, _ = sessions
    lesson = tmp_path / "lesson"
    train(a.pipe, a.identity, a.evaluation, dataset=lesson, steps=30, lr=.01,
          start_offset=0, cancel=a.cancel, report=lambda _: None)
    a._snapshot()
    online(a, late)
    original = mixed(late)
    anchor = late.pipe.tip
    saved = late.pipe.root / "study-baseline.json"
    baseline = saved.read_bytes()
    # While separated, a lesson improves the exam but hurts some subjects.
    online(a)
    with pytest.MonkeyPatch.context() as patch:
        if cleanup:
            # Simulate previously accumulated full copies while late is offline.
            patch.setattr(a.pipe, "_compact", lambda state: None)
        step = train(a.pipe, a.identity, a.evaluation, dataset=lesson, steps=gap,
                     lr=.001 if gap == 1 else .00001, start_offset=1, cancel=a.cancel, report=lambda _: None)
    a._snapshot()
    assert step["accepted"] and step["after"] < step["before"]
    assert a.model["generation"] - late.model["generation"] == gap
    active = mixed(a)
    if cleanup:
        # No raw or compressed historical copy is available on the
        # advancing reader by the time the participant reconnects.
        for _ in range(1000):
            a.cleanup.advance(a)
            if not a.cleanup.walk:
                break
        assert not a.cleanup.deferred and a.cleanup.freed > 0
        assert not list(a.worker.root.glob("*/*.vd1"))
        assert {f.stem for f in a.worker.root.glob("*/*.safetensors")} == {
            d[7:] for d in a.pipe.state["digests"]}
        assert a.pipe.study_records.read(a.pipe, anchor) == original.limits
        a.retention = NetworkRetention()
    online(a, late)
    assert late.pipe.tip == anchor
    assert late.status()["network_retention"]["state"] == "declined"
    assert a.status()["network_retention"]["state"] == "recovering"
    assert active.network_limits == original.limits
    before = active.excess(active.measure(a.pipe, a.pipe.state), original.limits)
    assert before and set(active.recovery_topics) == set(before)
    if gap == 1:
        assert a.train_once(lesson, lr=.0001, start=0)["accepted"]
        after = active.excess(active.measure(a.pipe, a.pipe.state), original.limits)
        assert after and after.keys() <= before.keys() and sum(after.values()) < sum(before.values())
        late.refresh(late.wire.refresh())
        assert late.pipe.tip == anchor
    assert a.train_once(lesson, lr=.001 if gap == 1 else .0003, start=3)["accepted"]
    online(a, late)
    assert late.pipe.tip == a.pipe.tip != anchor
    assert saved.read_bytes() == baseline
    for pool in (a, late):
        p = pool.pipe
        assert pool.status()["synced"]
        assert p.journal.verify(p.tip)["generation"] == step["generation"] + (2 if gap == 1 else 1)
        scores = StudyGuard.for_measurement(p).measure(p, p.state)
        assert len(scores) == 7 and TOLERANCE == .00001
        assert all(scores[k] <= p.study_guard.limits[k] + .00001 for k in scores)
        assert abs(p._measure(p.state) - p.state["loss"]) <= .00001
    assert a.status()["network_retention"]["state"] == "protected"
    assert late.train_once(lesson, lr=.001 if gap == 1 else .0003, start=4)["accepted"]
    online(a, late)
    assert a.pipe.tip == late.pipe.tip and a.status()["synced"] and late.status()["synced"]


def test_book_only_proposals_use_measured_limits_without_enrollment(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    peer = mixed(b)
    def scores(self, pipe, state, cancel=None):
        value = dict(peer.limits)
        if "_trial" in state:
            value["science"] += .001
        return value
    monkeypatch.setattr(StudyGuard, "measure", scores)
    before = a.pipe.tip
    assert not a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    assert a.pipe.tip == before and not a.pipe.study_guard
    assert a.pipe.network_guard.network_limits == peer.limits
    assert "study_anchor" not in a._hello() and not (a.pipe.root / "study-baseline.json").exists()


def test_refusal_survives_history_moving_during_evaluation(sessions, tmp_path, monkeypatch):
    a, b, late = sessions
    online(a, b, late)
    old = late.pipe.tip
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    first = a.pipe.tip
    b.refresh(b.wire.refresh())
    guard = mixed(late)
    def decline(*args):
        return dict(guard.limits, science=guard.limits["science"] + .1)
    monkeypatch.setattr(guard, "measure", decline)
    late.refresh(late.wire.refresh())
    assert late.pipe.tip == old and late._hello()["study_failed"] == ["science"]
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    second = a.pipe.tip
    late._history(second, [a.pipe.owner])
    late._checking = second, "checking"
    row = late._hello()
    assert row["history_tip"] == second and "study_failed" not in row
    assert row["study_refusal"] == [first, ["science"]]
    a._remember(late.pipe.owner, row)
    b.refresh(b.wire.refresh())
    a.refresh(a.wire.refresh())
    detail = next(p for p in a.status()["reader_activity"]["peers"] if p["generation"] == 0)
    assert detail["study_failed"] == ["Science"] and detail["rejected_generation"] == 1
    assert detail["catchup_status"] == "checking" and detail["retention"] == "measured"


def test_protected_rejoin_is_bounded_even_when_history_reports_change(sessions, tmp_path, monkeypatch):
    from velveteen import parallel_pool
    a, late, _ = sessions
    online(a, late)
    mixed(late)
    mixed(a)
    for _ in range(2):
        assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    a._probe([])
    a._sync()
    assert a.retention.status["state"] == "protected"
    clock = [parallel_pool.time.monotonic()]
    monkeypatch.setattr(parallel_pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    assert a._catchup()["remaining"] == parallel_pool.REJOIN_SECONDS
    for _ in range(3):
        clock[0] += 40
        row = dict(late._hello(), history_tip=a.pipe.tip, catchup_status="checking")
        a._remember(late.pipe.owner, row)
        a._sync(before_lesson=True)
    assert a._catchup() is None
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    a._sync()
    assert a._catchup() is None  # Another generation cannot restart the wait.
    online(a, late)
    assert a.pipe.tip == late.pipe.tip and a.status()["synced"]


def test_missing_candidate_differs_from_corrupt_transfer_and_decline(sessions, tmp_path, monkeypatch):
    a, late, _ = sessions
    online(a, late)
    guard = mixed(late)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    digest = a.pipe.state["digests"][1]
    for peer in (a, late):
        path = peer.worker._path(peer.pipe.space, digest)
        if path.exists():
            path.rename(path.with_suffix(".missing"))
    late.refresh(late.wire.refresh())
    info = late.status()["network_retention"]
    assert info["state"] == "missing" and info["reason"] == "candidate"
    assert late._hello()["catchup_status"] == "missing" and not guard.declined
    original = late.call
    def corrupt(agent, op, meta, *args, **kwargs):
        if op == "read" and meta["digest"] == digest:
            return dict(digest=digest), b"corrupt"
        return original(agent, op, meta, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(late, "call", corrupt)
        late.refresh(late.wire.refresh())
        assert late.status()["network_retention"]["state"] == "retry"
        assert not guard.declined and late._hello()["catchup_status"] == "retry"
    path = a.worker._path(a.pipe.space, digest)
    path.with_suffix(".missing").rename(path)
    online(a, late)
    assert a.pipe.tip == late.pipe.tip and late.status()["synced"]


def test_new_solo_baseline_stages_remain_measurable_after_restart(sessions, tmp_path):
    a, *_ = sessions
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    guard = mixed(a)
    for _ in range(2):
        assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    again = restart(a)
    try:
        body = again.pipe.journal.verify(guard.baseline_tip)
        assert network_retention._measure(again.pipe, body) == guard.limits
    finally:
        again.close()


def test_delayed_report_walk_is_incremental_and_cannot_follow_a_fork(monkeypatch):
    chain = [content(f"delayed {i}".encode()) for i in range(606)]
    bodies = {key: dict(previous=chain[i - 1] if i else None, generation=i, digests=[key])
              for i, key in enumerate(chain)}
    guard = SimpleNamespace(items={"science": None}, selected_scores=lambda _: {"science": 1.},
                            excess=StudyGuard.excess)
    p = SimpleNamespace(study_guard=guard, journal=SimpleNamespace(read=bodies.__getitem__))
    def missing(*args):
        raise ValueError("unavailable")
    monkeypatch.setattr(network_retention, "_measure", missing)
    n = NetworkRetention()
    row = n.remember(dict(tip=chain[1], study_anchor=chain[1], history_tip=chain[600],
                          catchup_status="checking", study_refusal=[chain[50], ["science"]]), None)
    for index in range(600, 604):
        p.tip, p.state = chain[index], bodies[chain[index]]
        n.update(p, {"reader": row}, {chain[1]: 1})
        assert guard.recovery_topics == (() if index < 602 else ("science",))
        assert not guard.network_limits and 0 <= n.remaining <= 256
    p.tip = content(b"other selection")
    p.state = dict(previous=chain[1], generation=2, digests=[p.tip])
    n.update(p, {"reader": row}, {chain[1]: 1})
    assert not guard.recovery_topics and not guard.network_limits


def test_unrelated_reports_cannot_starve_other_baseline_proofs(monkeypatch):
    chain = [content(f"shared {i}".encode()) for i in range(600)]
    bodies = {key: dict(previous=chain[i - 1] if i else None, generation=i, digests=[key])
              for i, key in enumerate(chain)}
    guard = SimpleNamespace(items={"science": None}, selected_scores=lambda _: {"science": 1.},
                            excess=StudyGuard.excess)
    p = SimpleNamespace(study_guard=guard, journal=SimpleNamespace(read=bodies.__getitem__),
                        state=bodies[chain[-1]], tip=chain[-1])
    n = NetworkRetention()
    monkeypatch.setattr(network_retention, "_measure", lambda pipe, body: {"science": 1.1})
    for i in range(6):
        bad = n.remember(dict(tip=chain[1], study_anchor=chain[1],
                              study_refusal=[content(f"fake{i}".encode()), ["science"]]), None)
        n.update(p, {"one": bad, "two": dict(tip=p.tip, study_anchor=chain[0])}, {chain[1]: 1})
        assert 0 <= n.remaining <= 256
    assert n.status["peers"] == 2 and not n.status["pending"] and not guard.recovery_topics
