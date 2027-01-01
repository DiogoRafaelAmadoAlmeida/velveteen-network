"""Long shared histories over the existing authenticated desktop calls."""
from types import SimpleNamespace
import zlib

import pytest

from test_parallel_pool import sessions
from test_shared_history import journal, keys, signed, step
from velveteen import enrollment as en, parallel_pool, shared_history
from velveteen.shared_history import MAX_PAGE_RECORDS


def test_negotiated_page_checks_compressed_and_expanded_bounds(sessions, tmp_path):
    source, peer, _ = sessions
    count = 2 * MAX_PAGE_RECORDS + 3
    tip = _branch(source, tmp_path, count)
    _connect(source, peer)
    original = source.pipe.journal.page(tip, peer.pipe.tip)
    assert len(original.splitlines()) == MAX_PAGE_RECORDS
    request = dict(genesis=peer.pipe.space, tip=tip, until=peer.pipe.tip, page="zlib-v1")
    meta, packed = source.handle(peer.pipe.owner, "shared/record", request)
    assert meta == {"page": "zlib-v1"} and len(packed) < len(original)
    parts = shared_history.unpack_page(packed)
    assert len(parts) == count and parts[0] == source.pipe.journal.raw(tip)
    for bad in (packed[:-1], packed + b"x", packed * 2, b"garbage", zlib.compress(b"x" *
                (shared_history.MAX_RECORD + 1)), zlib.compress(b"a\n" * shared_history.PACKED_PAGE_RECORDS + b"a")):
        with pytest.raises(ValueError):
            shared_history.unpack_page(bad)


def _branch(source, tmp_path, count):
    # Only the first update has real weights. Later signed records exercise
    # history verification independently of candidate selection.
    assert source.train_once(tmp_path / "lesson")["accepted"]
    tip, parent = source.pipe.tip, source.pipe.state
    for generation in range(2, count + 1):
        state = dict(parent, generation=generation,
                     digests=[en.digest([generation, i]) for i in range(len(parent["digests"]))])
        evidence = dict(parent["evidence"], before=parent["loss"], after=parent["loss"] - .0001)
        tip, parent = source.pipe.journal.append(tip, state, "train", source.pipe.key, **evidence)
    return tip


def _connect(source, recipient):
    peers = recipient.wire.instances
    peers.clear()
    peers.update({p.pipe.owner: p for p in (source, recipient)})
    recipient._probe(peers)


def test_missing_page_resumes_from_another_holder_without_trusting_the_suffix(sessions, tmp_path, monkeypatch):
    source, peer, relay = sessions
    count = 2 * MAX_PAGE_RECORDS + 3
    tip = _branch(source, tmp_path, count)
    _connect(source, peer)
    target = peer.pipe.journal
    before = target._used
    original = peer.wire.call
    requests = []

    def interrupt(agent, op, meta, *args, **kwargs):
        if op == "shared/record":
            requests.append(meta["tip"])
            if len(requests) == 3:
                raise TimeoutError
        return original(agent, op, meta, *args, **kwargs)

    monkeypatch.setattr(peer.wire, "call", interrupt)
    with pytest.raises(ValueError, match="missing shared model history"):
        peer._history(tip, [source.pipe.owner])
    assert len(requests) == 3 and len(target._retry) == 2 * MAX_PAGE_RECORDS
    assert target._used == before and not target._path(tip).exists()
    assert peer.status()["network_generation"] == peer.model["generation"] == 0
    with pytest.raises(FileNotFoundError):
        target.raw(tip)

    relay.pipe.journal.sync(tip, source.pipe.journal.raw)
    _connect(relay, peer)
    assert peer._history(tip, [relay.pipe.owner]) == target.verify(tip)
    assert requests[3:] == [requests[2]]
    assert peer.status()["network_generation"] == count and peer.model["generation"] == 0
    assert not target._retry and target._retry_bytes == 0
    assert target._used == sum(p.stat().st_size for p in target.root.iterdir())


def test_slow_download_renews_membership_between_pages(sessions, tmp_path, monkeypatch):
    source, peer, _ = sessions
    tip = _branch(source, tmp_path, 3 * MAX_PAGE_RECORDS)
    clock = [1000.]
    monkeypatch.setattr(parallel_pool, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    _connect(source, peer)
    original = peer.wire.call

    def slow(agent, op, *args, **kwargs):
        reply = original(agent, op, *args, **kwargs)
        if op == "shared/record":
            clock[0] += 18
        return reply

    monkeypatch.setattr(peer.wire, "call", slow)
    peer._history(tip, [source.pipe.owner])
    assert peer.status()["network_generation"] == 3 * MAX_PAGE_RECORDS
    assert source.pipe.owner in peer.members() and peer.pipe.owner in source.members()
    assert sum(op == "shared/status" for op, _, _ in peer.wire.calls) >= 2


def test_signed_but_disconnected_generation_is_rejected_after_retry(tmp_path, keys):
    source, peer = journal(tmp_path / "a"), journal(tmp_path / "b")
    first, _ = step(source, source.genesis, keys[0])
    _, body = step(source, first, keys[0], before=4.9, after=4.8)
    tip, raw = signed(dict(body, generation=99), keys[0])

    def fetch(item):
        if item == tip:
            return raw
        raise TimeoutError

    with pytest.raises(TimeoutError):
        peer.sync(tip, fetch, resumable=True)
    assert tip in peer._retry
    with pytest.raises(ValueError, match="does not continue"):
        peer.sync(tip, source.raw, resumable=True)
    assert not peer._path(tip).exists() and tip not in peer._anchored
    assert not peer._retry and peer._retry_bytes == 0


@pytest.mark.parametrize("bound", ["MAX_RETRY_BYTES", "MAX_RETRY_RECORDS"])
def test_retry_cache_bounded_across_different_tips(tmp_path, keys, monkeypatch, bound):
    source, peer = journal(tmp_path / "a"), journal(tmp_path / "b")
    one, _ = step(source, source.genesis, keys[0])
    tips = [step(source, one, key, before=4.9, after=4.8)[0] for key in keys]
    largest = max(len(source.raw(tip)) for tip in tips)
    monkeypatch.setattr(shared_history, bound, largest if bound == "MAX_RETRY_BYTES" else 1)

    def interrupted(item):
        if item == one:
            raise TimeoutError
        return source.raw(item)

    for tip in tips:
        with pytest.raises(TimeoutError):
            peer.sync(tip, interrupted, resumable=True)
        assert list(peer._retry) == [tip]
        assert peer._retry_bytes == len(source.raw(tip)) <= largest
    assert peer.sync(tips[0], source.raw, resumable=True) == source.read(tips[0])
