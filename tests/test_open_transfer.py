"""Signal-only transfers using disposable local identities and an in-process signal double."""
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
