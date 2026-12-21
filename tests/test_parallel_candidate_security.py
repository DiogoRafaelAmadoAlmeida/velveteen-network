"""Authenticated shared-model calls with disposable workers and no network traffic."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from test_parallel_pool import online, restart, sessions
from velveteen import parallel_worker
from velveteen.parallel_worker import content, encode


STEP = content(b"identical caller-supplied step")


def _call(sender, host, operation, meta, payload=b""):
    return sender.call(host.pipe.owner, operation, meta, payload)


def _backward(sender, host, gradient, *, staged=True):
    digest = host.pipe.state["digests"][1]
    request = host.pipe._meta(1, digest, step=STEP)
    sample = torch.linspace(-1, 1, host.pipe.config.d_model).reshape(1, 1, -1)
    _call(sender, host, "forward", request, encode(sample))
    backward = dict(request, lr=.01)
    if staged:
        backward["stage"] = True
    result, _ = _call(sender, host, "backward", backward, encode(sample * gradient))
    assert result["parent"] == digest and result["digest"] != digest
    assert bool(result.get("staged")) == staged
    return host.pipe._meta(1, result["digest"], **({"trial": STEP} if staged else {}))


def test_same_step_on_two_learners_does_not_authorize_another_learners_weights(sessions):
    a, b, host = sessions
    online(a, b, host)
    baseline = host.worker.used
    first = _backward(a, host, 1)
    second = _backward(b, host, -1)
    assert first["digest"] != second["digest"]
    _, first_bytes = _call(a, host, "read", first)
    _, second_bytes = _call(b, host, "read", second)
    assert content(first_bytes) == first["digest"] and content(second_bytes) == second["digest"]
    assert host.worker.used == baseline + len(first_bytes) + len(second_bytes)
    for op in ("read", "forward", "promote"):
        with pytest.raises(ValueError, match="candidate|attempt"):
            _call(b, host, op, first)
    # Neither a durable read nor a disk backup check can find temporary bytes.
    plain = host.pipe._meta(1, first["digest"])
    with pytest.raises(ValueError):
        _call(a, host, "read", plain)
    assert _call(a, host, "stored", plain)[0]["present"] is False
    _call(b, host, "forget", {"step": STEP})
    assert host.worker.used == baseline + len(first_bytes)
    assert _call(a, host, "read", first)[1] == first_bytes
    with pytest.raises(ValueError):
        _call(b, host, "promote", second)
    assert _call(a, host, "promote", first)[0]["digest"] == first["digest"]
    for sender in (a, b):
        _call(sender, host, "forget", {"step": STEP})
        for op in ("delete", "remove", "discard", "trim", "purge"):
            with pytest.raises(ValueError, match="unknown shared operation"):
                _call(sender, host, op, {**plain, "keep": []})
    assert _call(b, host, "read", plain)[1] == first_bytes
    assert host.worker.used == baseline + len(first_bytes)
    assert not host.worker.trials


def test_late_messages_after_expiry_cannot_resurrect_a_candidate(sessions, monkeypatch):
    a, b, host = sessions
    online(a, b, host)
    # Advance only the worker's clock, leaving authenticated membership leases intact.
    now = 100.
    monkeypatch.setattr(parallel_worker, "time", SimpleNamespace(monotonic=lambda: now))
    baseline = host.worker.used
    expired = _backward(a, host, 1)
    now += parallel_worker.MAX_TAPE_AGE - 1
    current = _backward(b, host, -1)
    now += 2
    for op in ("read", "promote"):
        with pytest.raises(ValueError):
            _call(a, host, op, expired)
    for _ in range(2):
        _call(a, host, "forget", {"step": STEP})
    assert not host.worker._path(host.pipe.space, expired["digest"]).exists()
    _, block = _call(b, host, "read", current)
    assert content(block) == current["digest"] and host.worker.used == baseline + len(block)
    _call(b, host, "forget", {"step": STEP})
    assert host.worker.used == baseline and not host.worker.trials


def test_heartbeat_can_resume_after_another_learner_disappears_without_forget(sessions, monkeypatch):
    a, b, host = sessions
    online(a, b, host)
    now = 100.
    monkeypatch.setattr(parallel_worker, "time", SimpleNamespace(monotonic=lambda: now))
    baseline = host.worker.used
    _backward(a, host, 1)
    host.worker.set_disk_budget(host.worker.used + 1)
    with pytest.raises(parallel_worker.StorageFull):
        _backward(b, host, -1)
    assert host.worker.storage_blocked and host.worker.used < host.worker.disk_budget
    # No incoming calls. The local reader's quota check alone must release A's reservation.
    now += parallel_worker.MAX_TAPE_AGE + 1
    assert not host.worker.storage_blocked and host.worker.used == baseline
    _backward(b, host, -1)
    _call(b, host, "forget", {"step": STEP})
    assert not host.worker.trials and host.worker.used == baseline


def test_legacy_learner_backward_without_stage_is_durable_even_after_forget(sessions):
    learner, host, _ = sessions
    online(learner, host)
    old = _backward(learner, host, 1, staged=False)
    _, block = _call(learner, host, "read", old)
    assert not host.worker.trials
    # A newer learner can independently compute the same bytes and discard them.
    new = _backward(learner, host, 1)
    assert old["digest"] == new["digest"]
    _call(learner, host, "forget", {"step": STEP})
    reopened = restart(host)
    try:
        assert reopened.worker.read(reopened.pipe.space, old["digest"]) == block
    finally:
        reopened.close()


def test_new_learner_uses_durable_results_from_an_older_worker(sessions, tmp_path, monkeypatch):
    learner, host, _ = sessions
    online(learner, host)
    serve = host.pipe.serve
    legacy_digests = set()

    def old_worker(agent, operation, meta, payload):
        # v0.1.6 ignores extra fields, persists every backward result and has no promote RPC.
        assert operation != "promote"
        request = {key: value for key, value in meta.items() if key not in ("stage", "trial")}
        reply, result = serve(agent, operation, request, payload)
        if operation == "backward":
            assert meta["stage"] is True and "staged" not in reply
            legacy_digests.add(reply["digest"])
        return reply, result

    monkeypatch.setattr(host.pipe, "serve", old_worker)
    assert learner.train_once(tmp_path / "lesson")["accepted"]
    signed = learner.pipe.journal.verify(learner.pipe.tip)
    assert legacy_digests and legacy_digests.issubset(signed["digests"])
    assert all(host.worker.read(host.pipe.space, digest) for digest in legacy_digests)


def test_concurrent_rejection_preserves_the_same_bytes_signed_by_another_learner(
        sessions, tmp_path, monkeypatch):
    winner, other, _ = sessions
    online(winner, other)
    ready, finish = Event(), Event()
    original = other.pipe._evaluate
    candidates = []

    def reject(state, windows):
        score = original(state, windows)
        if "_trial" in state:
            candidates.append(state["digests"])
            ready.set()
            assert finish.wait(30)
            return score + 100
        return score

    monkeypatch.setattr(other.pipe, "_evaluate", reject)
    with ThreadPoolExecutor(max_workers=1) as threads:
        losing = threads.submit(other.train_once, tmp_path / "lesson")
        try:
            assert ready.wait(30)
            assert winner.train_once(tmp_path / "lesson")["accepted"]
            tip = winner.pipe.tip
            signed = winner.pipe.journal.verify(tip)
            assert candidates == [signed["digests"]]
        finally:
            finish.set()
        assert not losing.result(timeout=30)["accepted"]
    for peer in (winner, other):
        assert not peer.worker.trials and not peer.worker.tapes
        assert peer.pipe.journal.verify(tip) == signed
        for digest in signed["digests"]:
            assert content(peer.worker.read(peer.pipe.space, digest)) == digest
    # Only the rejecting learner survives. Its promoted peer backups must still work.
    survivor = restart(other)
    try:
        online(survivor)
        assert survivor.pipe.tip == tip and survivor.model["generation"] == 1
    finally:
        survivor.close()
