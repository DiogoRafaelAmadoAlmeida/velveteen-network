"""Exercise exact transfers, trial isolation and mixed-version fallback."""
import zlib

import pytest

from test_parallel_candidate_security import _backward, _call
from test_parallel_pool import online, sessions
from velveteen import layer_delta, shared_model
from velveteen.parallel_worker import content


def test_binary_delta_is_bounded_and_exact():
    base = bytes(range(256)) * 100 + b"abc"
    new = base[:80] + b"changed" + base[87:]
    encoded = layer_delta.pack(base, new)
    assert len(encoded) < len(new) // 10
    assert layer_delta.restore(base, encoded, content(new)) == new
    assert layer_delta.pack(base, new[:-1]) is None and layer_delta.pack(b"x", b"y") is None
    for bad in (b"", b"bad", encoded[:-1], encoded + b"a", encoded + encoded,
                zlib.compress(bytes(len(base) + 1)), zlib.compress(bytes(len(base) - 1))):
        with pytest.raises(ValueError):
            layer_delta.restore(base, bad, content(new))
    with pytest.raises(ValueError, match="incorrect"):
        layer_delta.restore(base, encoded, content(base))


def test_delta_read_still_requires_authority_over_trial_and_exact_base(sessions):
    a, b, host = sessions
    online(a, b, host)
    request = _backward(a, host, 1)
    base = host.pipe.state["digests"][1]
    original = _call(a, host, "read", request)[1]
    with pytest.raises(ValueError, match="candidate|attempt"):
        _call(b, host, "read", dict(request, prefer_delta=base))
    ack, packed = _call(a, host, "read", dict(request, prefer_delta=base))
    assert ack["delta_from"] == base
    assert layer_delta.restore(a.worker.read(a.pipe.space, base), packed, ack["digest"]) == original
    ack, raw = _call(a, host, "read", dict(request, prefer_delta=request["digest"]))
    assert "delta_from" not in ack and raw == original
    with pytest.raises(ValueError):
        _call(a, host, "backup", dict(request, delta_from=base), packed + b"extra")
    assert not host.worker._path(host.pipe.space, request["digest"]).exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_replay_matches_every_worker_and_preserves_backup_and_promotion(sessions, tmp_path, monkeypatch, legacy):
    a, b, _ = sessions
    if legacy:
        hello = b._hello
        monkeypatch.setattr(b, "_hello", lambda: {k: v for k, v in hello().items()
                                                  if k not in ("layer_codec", "reader_totals")})
    online(a, b)
    a.wire.calls.clear()
    trial = b.pipe.serve
    staged = {}

    def observe(agent, op, meta, payload):
        reply, result = trial(agent, op, meta, payload)
        if op == "backward":
            i = meta["index"]
            query = a.pipe._meta(i, reply["digest"], trial=meta["step"])
            staged[i] = trial(agent, "read", query, b"")[1]
        return reply, result

    monkeypatch.setattr(b.pipe, "serve", observe)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    calls = a.wire.calls
    assert staged and not any(op == "shared/read" for op, m, _ in calls)
    assert {m["index"] for op, m, _ in calls if op == "shared/promote"} == staged.keys()
    uploads = [(m, data) for op, m, data in calls if op in ("shared/backup", "shared/put")]
    assert uploads and all(("delta_from" in m) != legacy for m, _ in uploads)
    for i, digest in enumerate(a.pipe.state["digests"]):
        raw = a.worker.read(a.pipe.space, digest)
        assert b.worker.read(b.pipe.space, digest) == raw == staged.get(i, raw)
    assert not a.worker.trials and not b.worker.trials
    assert a.pipe._inputs is a.pipe._transfers is None
    assert a.pipe._measure(a.pipe.state) == pytest.approx(a.pipe.state["loss"])


def cold_reader(sessions):
    """Make one unassigned block genuinely remote even after a two-host placement."""
    online(*sessions)
    assert all(p.status()["synced"] and p.status()["backed_up"] for p in sessions)
    state = sessions[0].pipe.state
    digest, hosts = state["digests"][-1], state["placements"][-1]
    assert len(set(hosts)) == 2
    for peer in sessions:
        if peer.pipe.owner in hosts:
            assert content(peer.worker.read(peer.pipe.space, digest)) == digest
    a = next(p for p in sessions if p.pipe.owner not in hosts)
    # A previous assignment may have left an extra disk copy on this
    # disposable reader. Keep both assigned replicas intact.
    path = a.worker._path(a.pipe.space, digest)
    if path.exists():
        a.worker.used -= path.stat().st_size
        path.unlink()
    return a


def test_three_holders_can_reuse_a_parent_fetched_only_for_scoring(sessions, tmp_path):
    a = cold_reader(sessions)
    missing = {d for d in a.pipe.state["digests"][1:] if not a.worker._path(a.pipe.space, d).exists()}
    # Growth may already have warmed the reader's exam cache during adoption.
    # Start cold so the test still proves that the first read is reused.
    a.worker.handle(a.pipe.space, "trim", {"keep": a.pipe.state["digests"]})
    a.wire.calls.clear()
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    reads = [m for op, m, _ in a.wire.calls if op == "shared/read"]
    assert missing <= {m["digest"] for m in reads}
    assert not any(m.get("trial") for m in reads)
    assert a.pipe._transfers is None
    online(*sessions)
    assert all(p.pipe.tip == a.pipe.tip and p.status()["backed_up"] for p in sessions)


def test_repeated_rejections_reuse_only_selected_bytes_without_faking_a_replica(sessions, tmp_path):
    a = cold_reader(sessions)
    pipe, worker = a.pipe, a.worker
    before = pipe.tip
    saved = set(pipe.state["digests"])
    missing = {d for d in saved if not worker._path(pipe.space, d).exists()}
    worker.handle(pipe.space, "trim", {"keep": list(saved)})
    for attempt in range(2):
        a.wire.calls.clear()
        assert not a.train_once(tmp_path / "lesson", lr=1e-80)["accepted"]
        reads = [m["digest"] for op, m, _ in a.wire.calls if op == "shared/read"]
        assert sorted(reads) == (sorted(missing) if attempt == 0 else [])
        assert any(op == "shared/backward" for op, _, _ in a.wire.calls)
        assert pipe.tip == before and not worker.trials
        assert worker.current_bytes == sum(row[2] for row in worker.cache.values()) <= worker.budget
        assert {k[1] for k in worker.cache if k[2] is None} == missing
        for digest in missing:
            assert content(worker.remote_bytes(pipe.space, digest)) == digest
            with pytest.raises((ValueError, FileNotFoundError)):
                worker.read(pipe.space, digest)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    assert not {k[1] for k in worker.cache if k[2] is None} - set(pipe.state["digests"])
    online(*sessions)
    assert all(p.status()["synced"] and p.status()["backed_up"] for p in sessions)


def test_exam_cache_is_optional_bounded_and_rechecks_content(sessions):
    a = sessions[0]
    pipe, worker = a.pipe, a.worker
    raw = worker.read(pipe.space, pipe.state["digests"][1])
    digest = content(raw)
    used = worker.current_bytes
    worker.budget = used + len(raw) - 1
    assert worker.remote_bytes(pipe.space, digest, raw) is None
    assert worker.current_bytes == used
    worker.budget += 1
    assert worker.remote_bytes(pipe.space, digest, raw) == raw
    worker.cache[pipe.space, digest, None, None] = None, b"wrong", len(raw)
    assert worker.remote_bytes(pipe.space, digest) is None
    assert worker.current_bytes == used
    assert worker.remote_bytes(pipe.space, digest, b"invalid") is None


def test_grouped_remote_checks_verify_each_assignment_and_repair_a_missing_file(sessions, monkeypatch):
    a, b, c = sessions
    online(a, b, c)
    for p in sessions:
        p.wire.calls.clear()
    a.pipe.rebalance()
    groups = [meta["rows"] for op, meta, _ in a.wire.calls if op == "shared/checks"]
    expected = [(i, d) for i, d in enumerate(a.pipe.state["digests"])
                for host in a.pipe.state["placements"][i] if host != a.pipe.owner]
    assert len(groups) == 2 and sorted(tuple(r) for g in groups for r in g) == sorted(expected)
    assert not any(op == "shared/check" for op, _, _ in a.wire.calls)
    i = next(i for i, row in enumerate(a.pipe.state["placements"]) if b.pipe.owner in row)
    digest = a.pipe.state["digests"][i]
    path = b.worker._path(b.pipe.space, digest)
    original = path.read_bytes()
    path.unlink()
    b.worker.used -= len(original)
    a.wire.calls.clear()
    a.pipe.rebalance()
    assert path.read_bytes() == original
    assert [m["digest"] for op, m, _ in a.wire.calls if op == "shared/put"] == [digest]
    # An incomplete reply proves nothing. An older peer gets individual checks.
    send = a.wire.call
    hello = c._hello
    monkeypatch.setattr(c, "_hello", lambda: {k: v for k, v in hello().items() if k != "group_checks"})
    a._probe([])

    def incomplete(agent, op, meta, *args, **kwargs):
        ack, data = send(agent, op, meta, *args, **kwargs)
        if op == "shared/checks":
            assert agent == b.pipe.owner
            return {"checked": ack["checked"][:-1]}, data
        return ack, data

    monkeypatch.setattr(a.wire, "call", incomplete)
    a.wire.calls.clear()
    a.pipe.rebalance()
    assert sum(op == "shared/checks" for op, _, _ in a.wire.calls) == 1
    assert sum(op == "shared/check" for op, _, _ in a.wire.calls) == len(expected)


def test_group_check_rejects_unbounded_and_private_trial_requests(sessions, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    pair = [1, a.pipe.state["digests"][1]]
    query = dict(config=a.pipe.config.to_dict(), rows=[pair])
    for extra in (dict(rows=[]), dict(rows=[pair]*17), dict(rows=[pair, pair]),
                  dict(rows=[[True, pair[1]]]), dict(rows=[[1, "bad"]]), dict(trial=content(b"trial"))):
        with pytest.raises(ValueError, match="check group"):
            _call(a, b, "checks", {**query, **extra})
    monkeypatch.setattr(shared_model, "CHECK_BYTES", 1)
    with pytest.raises(ValueError, match="check group"):
        _call(a, b, "checks", query)


def test_rounding_difference_reads_actual_trial_and_missing_base_retries_full(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    compute = shared_model.backward_block

    def different(*args):
        raw, gradient = compute(*args)
        return raw[:-1] + bytes([raw[-1] ^ 1]), gradient

    monkeypatch.setattr(shared_model, "backward_block", different)
    send = a.wire.call
    replies = []
    missing = []

    def observe(agent, op, meta, payload=b"", **kw):
        if "delta_from" in meta and not missing:
            missing.append(meta["digest"])
            meta = dict(meta, delta_from=content(b"missing base"))
        reply, data = send(agent, op, meta, payload, **kw)
        if op == "shared/read" and meta.get("trial"):
            replies.append(reply)
        return reply, data

    monkeypatch.setattr(a.wire, "call", observe)
    assert a.train_once(tmp_path / "lesson", lr=.001)["accepted"]
    assert replies and all("delta_from" in reply for reply in replies)
    assert missing and any(m.get("digest") == missing[0] and content(data) == missing[0]
                           for _, m, data in a.wire.calls)
    assert all(b.worker.read(b.pipe.space, d) for d in a.pipe.state["digests"])
    assert a.pipe._measure(a.pipe.state) == pytest.approx(a.pipe.state["loss"])


def test_lost_staged_result_cannot_commit_from_replay_alone(sessions, tmp_path, monkeypatch):
    a, b, _ = sessions
    online(a, b)
    tip = a.pipe.tip
    send = a.wire.call

    def expire(agent, op, meta, payload=b"", **kw):
        if op == "shared/promote":
            a.call(agent, "forget", dict(step=meta["trial"]))
        return send(agent, op, meta, payload, **kw)

    monkeypatch.setattr(a.wire, "call", expire)
    with pytest.raises(ValueError, match="attempt"):
        a.train_once(tmp_path / "lesson", lr=.001)
    assert a.pipe.tip == b.pipe.tip == tip and not a.worker.trials and not b.worker.trials
    assert a.totals.report()["attempts"] == 0
