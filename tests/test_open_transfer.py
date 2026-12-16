"""Signal-only transfers using disposable local identities and an in-process signal double."""
import base64
import json
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from test_continuous_education import lab
from velveteen.checkpoint_sync import CHUNK_BYTES
from velveteen.enrollment import digest
from velveteen.open_transfer import OpenTransfer
from velveteen.parallel_transfer import ParallelTransfer, PAYLOAD


@pytest.fixture()
def pair(lab, tmp_path):
    sender = OpenTransfer(lab.registry, lab.policy, tmp_path / "send", retention=2)
    receiver = OpenTransfer(lab.registry, lab.policy, tmp_path / "receive", timeout=1)
    sent = []

    def endpoint(author, recipient, other):
        def call(operation, *, remote_agent_pubkey, message):
            assert operation == "checkpoint-message" and remote_agent_pubkey == recipient
            sent.append((author, message["kind"], message["payload"]))
            other.handle({"from_agent": author, "message": message})
        return SimpleNamespace(call=call)

    client = endpoint("reader", "provider", sender)

    @contextmanager
    def provide():
        stop = threading.Event()
        threads = sender.start_provider(endpoint("provider", "reader", receiver), stop)
        try:
            yield
        finally:
            stop.set()
            for th in threads:
                th.join(timeout=3)
                assert not th.is_alive()

    try:
        yield SimpleNamespace(**locals())
    finally:
        sender.close()
        receiver.close()


def event(sender, target, ticket="", kind="inventory"):
    return {"from_agent": sender, "message": {"kind": kind, "model_id": target,
                                              "request_id": "a" * 32, "payload": ticket}}


def test_spill_reload_and_cleanup_preserve_per_content_permissions(pair, tmp_path):
    p = pair
    s, r = p.sender, p.receiver
    original = ParallelTransfer(p.lab.registry, p.lab.policy, tmp_path / "control")
    paths, refs = [], []
    for i in range(40):
        path = tmp_path / f"part-{i}.safetensors"
        path.write_bytes(bytes([i]) * (i+1))
        paths.append(path)
        refs.append(s.offer(path, {f"reader-{i}"}))
    first = refs[0]["id"]
    assert s.offer(paths[0], {"reader"}) == refs[0] == original.offer(paths[0], {"reader"})
    assert s.served[first]["paths"][PAYLOAD] == paths[0]
    assert len(s.served) <= s.retention and not s.authorized and not s.permissions
    # A grant for a different sum, or for checkpoints, cannot be used to see this sum.
    s.allow_checkpoint({"late"})
    for who in ("reader-39", "late", "unknown"):
        s.handle(event(who, first, "ticket"))
    assert s.requests.empty()
    s.handle(event("reader-0", first))
    assert s.requests.get_nowait()[0] == "reader-0"
    r.set_ticket("never send this ticket for an artifact")
    with p.provide():
        download = r.fetch(p.client, "provider", refs[0])
        assert download.read_bytes() == paths[0].read_bytes()
    assert p.sent[0] == ("reader", "inventory", "")
    assert r.received == 1
    r.finish_parent()
    assert not download.exists()
    s.release(first)
    assert s.served.get(first) is None
    s.handle(event("reader", first))
    assert s.requests.empty()
    assert s.served.get(refs[1]["id"]) is not None
    s.finish_parent()
    assert all(s.served.get(ref["id"]) is None for ref in refs)
    assert all(path.exists() for path in paths)


def test_checkpoint_ticket_is_author_target_and_epoch_bound(pair, tmp_path):
    p = pair
    s, r = p.sender, p.receiver
    seed = p.lab.active["model_id"]
    s._advertise(p.lab.seed, p.lab.active)
    other = digest("another advertised checkpoint")
    s.served[other] = s.served[seed]
    source = tmp_path / "private"
    source.write_bytes(b"committee work")
    proof = s.offer(source, {"committee"})["id"]
    checked = []

    def verify(sender, target, ticket):
        checked.append((sender, target, ticket))
        return (sender, target, ticket) == ("reader", seed, "authorized")

    s.set_verifier(verify)
    r.set_ticket("authorized")
    for e in [event("reader", proof, "authorized"), event("reader", digest("unknown"), "authorized"),
              event("reader", seed, "authorized", "chunk_request"), event("reader", seed),
              event("reader", seed, "å" * 129)]:
        s.handle(e)
    assert s.requests.empty() and not checked
    with p.provide():
        raw = r._pull(p.client, "provider", seed, "inventory")
        installed, transferred = r._receive(p.client, "provider", p.lab.active, json.loads(raw))
        assert transferred > 0 and installed.is_dir()
    assert p.sent[0] == ("reader", "inventory", "authorized")
    assert checked == [("reader", seed, "authorized")]
    for who, target in [("stranger", seed), ("reader", other), ("reader", proof)]:
        s.handle(event(who, target))
    assert s.requests.empty()
    for who, target, ticket in (("stranger", seed, "invalid"), ("reader", other, "authorized")):
        with pytest.raises(PermissionError):
            s._available(who, target, "inventory", ticket)
    s.allow_checkpoint({"existing"})
    s.finish_parent()
    for who in ("reader", "existing"):
        s.handle(event(who, seed))
        assert s.requests.get_nowait()[0] == who
    s.finish_parent(keep_checkpoints=False)
    for who in ("reader", "existing"):
        s.handle(event(who, seed))
        with pytest.raises(PermissionError):
            s._available(who, seed, "chunk_request", '["model.safetensors",0]')
    assert s.requests.empty()
    r.discard_downloads()
    assert installed.is_dir()
    r.finish_parent()
    assert installed.is_dir()


def test_bounded_ticket_validation_and_revocation_during_lookup(pair, monkeypatch):
    s = pair.sender
    seed = pair.lab.active["model_id"]
    s._advertise(pair.lab.seed, pair.lab.active)
    s.set_verifier(lambda *a: False)
    monkeypatch.setattr("velveteen.open_transfer.time.monotonic", lambda: s._time)
    for i in range(64):
        s.handle(event(f"reader-{i}", seed, "ticket"))
        if i < 8:
            s.requests.get_nowait()
    assert s.requests.empty()
    for ticket in ("", "a" * 257, "é" * 129, b"not a string"):
        with pytest.raises(ValueError):
            s.set_ticket(ticket)

    def verify(*args):
        s.finish_parent(keep_checkpoints=False)
        return True

    s.set_verifier(verify)
    with pytest.raises(PermissionError, match="expired"):
        s._available("reader", seed, "inventory", "proof")
    assert not s._permitted("reader", seed, "chunk_request", "")


def test_budget_backpressure_release_and_restart_erase_old_grants(lab, tmp_path):
    cache = tmp_path / "cache"

    def new():
        return OpenTransfer(lab.registry, lab.policy, cache, max_bytes=CHUNK_BYTES,
                            storage_bytes=CHUNK_BYTES)

    s = new()
    a, b = tmp_path / "one", tmp_path / "two"
    a.write_bytes(b"a" * (CHUNK_BYTES // 2))
    b.write_bytes(b"b" * (CHUNK_BYTES // 2))
    try:
        ref = s.offer(a, {"reader"})
        assert s.offer(a, {"second"}) == ref
        duplicate = tmp_path / "duplicate"
        duplicate.write_bytes(a.read_bytes())
        with pytest.raises(ValueError, match="storage"):
            s.offer(duplicate, {"reader"})
        with pytest.raises(ValueError, match="storage"):
            s.offer(b, {"reader"})
        assert s._usage() <= s.storage
        assert s.served[ref["id"]]["paths"][PAYLOAD] == a
        s.release(ref["id"])
        pending = s.offer(b, {"reader"})
        s.allow_checkpoint({"reader"})
        with pytest.raises(ValueError):
            s.allow_checkpoint({str(i) for i in range(129)})
    finally:
        s.close()
    assert not list(cache.glob(".open-*"))
    fresh = new()
    try:
        assert not fresh.served.get(pending["id"])
        fresh._advertise(lab.seed, lab.active)
        fresh.handle(event("reader", lab.active["model_id"]))
        assert fresh.requests.empty()
    finally:
        fresh.close()


def test_retire_duplicate_sources_preserves_alternate_and_permissions(pair, tmp_path):
    s = pair.sender
    paths = [tmp_path / f"equal-{i}" for i in range(3)]
    payload = b"same sum" * 100
    refs = []
    for i, path in enumerate(paths):
        path.write_bytes(payload)
        refs.append(s.offer(path, {f"reader-{i}"}))
    assert refs[0] == refs[1] == refs[2]
    target = refs[0]["id"]
    assert s._external == len(payload) * 3
    # Retire one inactive source and then the current serving source.
    for i, left in ((1, 2), (2, 1)):
        s.retire_source(paths[i])
        s.retire_source(paths[i])
        assert paths[i].read_bytes() == payload
        assert s._external == left * len(payload)
        paths[i].unlink()  # Only the owner removes the actual source.
        active = s._available("reader-0", target, "inventory", "")
        assert active["paths"][PAYLOAD].read_bytes() == payload
    assert s.served[target]["paths"][PAYLOAD] == paths[0]
    with pytest.raises(PermissionError):
        s._available("unrelated", target, "inventory", "")
    s.retire_source(paths[0])
    assert paths[0].is_file() and s._external == 0 and not s.served.get(target)
    assert not s._permitted("reader-0", target, "inventory", "")


def test_discard_protects_active_sources_and_only_removes_tracked_partials(pair, tmp_path, monkeypatch):
    s, r = pair.sender, pair.receiver
    original = tmp_path / "source"
    original.write_bytes(b"still advertised")
    first = s.offer(original, {"reader"})
    with pair.provide():
        cached = r.fetch(pair.client, "provider", first)
    assert r.offer(cached, {"next"}) == first
    other = tmp_path / "large"
    other.write_bytes(b"z" * (CHUNK_BYTES + 1))
    interrupted = s.offer(other, {"reader"})

    def incomplete(client, peer, target, kind, payload=""):
        if kind == "inventory":
            return json.dumps(s.served[target]["inventory"])
        if json.loads(payload)[1] == 0:
            return base64.b64encode(b"z"*CHUNK_BYTES).decode()
        raise TimeoutError

    monkeypatch.setattr(r, "_pull", incomplete)
    with pytest.raises(TimeoutError):
        r.fetch(None, "provider", interrupted)
    staged = r.directory / (interrupted["id"][7:] + ".partial")
    assert staged.stat().st_size == CHUNK_BYTES
    # An unverified inventory lookup is insufficient authority for deletion.
    unrelated = r.directory / digest("unrelated")[7:]
    unrelated.write_bytes(b"pre-existing")
    untouched = unrelated.with_suffix(".partial")
    untouched.write_bytes(b"untouched")
    monkeypatch.setattr(r, "_pull", lambda *args: "")
    with pytest.raises(FileNotFoundError):
        r.fetch(None, "provider", {**first, "id": "sha256:" + unrelated.name})
    r.discard_downloads()
    assert not staged.exists() and cached.is_file()
    assert unrelated.read_bytes() == b"pre-existing" and untouched.read_bytes() == b"untouched"
    assert r._available("next", first["id"], "inventory", "")["paths"][PAYLOAD] == cached
    r.retire_source(cached)
    assert cached.is_file()
    r.discard_downloads()
    assert not cached.exists()
    assert original.read_bytes() == b"still advertised"


def test_stream_hundreds_of_sums_below_one_transfer_budget(lab, tmp_path, monkeypatch):
    def make(name):
        return OpenTransfer(lab.registry, lab.policy, tmp_path / name, max_bytes=CHUNK_BYTES,
                            storage_bytes=CHUNK_BYTES, bytes_per_second=64 * CHUNK_BYTES)
    s, r = make("out"), make("in")

    def pull(client, peer, target, kind, payload=""):
        entry = s._available("reader", target, kind, payload)
        if kind == "inventory":
            return json.dumps(entry["inventory"])
        assert json.loads(payload) == [PAYLOAD, 0]
        return base64.b64encode(entry["paths"][PAYLOAD].read_bytes()).decode()

    monkeypatch.setattr(r, "_pull", pull)
    try:
        retained = tmp_path / "parent"
        retained.write_bytes(b"parent sum")
        keep = s.offer(retained, {"reader"})
        for i in range(220):
            source = tmp_path / f"sum-{i}"
            source.write_bytes(i.to_bytes(4, "big") * 1024)
            ref = s.offer(source, {"reader"})
            result = r.fetch(None, "provider", ref)
            assert result.read_bytes() == source.read_bytes()
            assert r._usage() <= r.storage and s._usage() <= s.storage
            r.discard_downloads()
            s.retire_source(source)
            assert not result.exists() and source.is_file()
            source.unlink()
        assert r.received == 220 * 4096 > 3 * r.storage
        assert s._external == retained.stat().st_size
        assert s.served[keep["id"]]["paths"][PAYLOAD] == retained
        assert r._db.execute("SELECT COUNT(*) FROM downloads").fetchone() == (0,)
        assert s._db.execute("SELECT COUNT(*) FROM permits").fetchone() == (1,)
    finally:
        s.close()
        r.close()


def test_checkpoint_grant_eviction_requires_new_ticket_and_preserves_active_pulls(lab, tmp_path):
    from velveteen.open_transfer import CHECKPOINT_CACHE

    s = OpenTransfer(lab.registry, lab.policy, tmp_path / "small", max_bytes=CHUNK_BYTES,
                     storage_bytes=CHUNK_BYTES)
    seed = lab.active["model_id"]
    other = digest("another checkpoint")
    checks = []

    def authorize(sender, target, ticket):
        checks.append((sender, target, ticket))
        return ticket == digest([sender, target])

    try:
        s.set_verifier(authorize)
        s._advertise(lab.seed, lab.active)
        s.served[other] = s.served[seed]
        before = s._usage()
        s.allow_checkpoint({"inactive", "downloading"})
        # The inventory is already queued while the registrar reads more pages.
        s.handle(event("downloading", seed))
        for page in range(500):
            s.allow_checkpoint({digest([page, i]) for i in range(16)})
        assert s._usage() == before and len(s._admissions) == CHECKPOINT_CACHE
        assert "downloading" not in s._admissions and "inactive" not in s._admissions
        who, request = s.requests.get_nowait()
        assert s._available(who, request["model_id"], request["kind"], request["payload"]) == s.served[seed]
        assert s._permitted("downloading", seed, "chunk_request", "")
        assert not s._permitted("downloading", other, "chunk_request", "")
        assert not s._permitted("inactive", seed, "inventory", "")
        assert not s._permitted("inactive", seed, "chunk_request", "")
        assert not checks
        with pytest.raises(PermissionError):
            s._available("inactive", seed, "inventory", digest(["downloading", seed]))
        ticket = digest(["inactive", seed])
        assert s._available("inactive", seed, "inventory", ticket) == s.served[seed]
        assert s._permitted("inactive", seed, "chunk_request", "")
        assert not s._permitted("inactive", other, "chunk_request", "")
        for i in range(2 * CHECKPOINT_CACHE):
            peer = f"verified-{i}"
            s._available(peer, seed, "inventory", digest([peer, seed]))
            assert s._permitted("downloading", seed, "chunk_request", "")
        assert s._usage() == before and len(s._pulls) == CHECKPOINT_CACHE
        assert not s._permitted("inactive", seed, "chunk_request", "")
        s._available("inactive", seed, "inventory", ticket)
        assert checks.count(("inactive", seed, ticket)) == 2
        s.finish_parent(keep_checkpoints=False)
        assert not s._admissions and not s._pulls
        assert not s._permitted("downloading", seed, "chunk_request", "")
    finally:
        s.close()
