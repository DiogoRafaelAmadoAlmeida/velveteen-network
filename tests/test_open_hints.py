"""Public control accelerators on the authenticated checkpoint signal, without a conductor."""
from copy import deepcopy
import threading
import time
from types import SimpleNamespace

import pytest

from test_continuous_education import lab
from test_open_transfer import event, pair
from velveteen import open_transfer as hints
from velveteen.authority import BALLOT
from velveteen.coordination import topic
from velveteen.dataset import canonical_json
from velveteen.enrollment import digest, sign
from velveteen.identity import load_identity
from velveteen.parallel_network import DOMAIN


def message(p, address, value):
    body = dict(at=address, value=value)
    return dict(body=body, signature=sign(load_identity(p.lab.keys[0]), DOMAIN, body))


def ballot(p):
    policy, parent, kind, slot = digest("policy"), p.lab.active["model_id"], "work", "0/0/0"
    address = topic(DOMAIN, policy, parent, kind, slot)
    result = {"tensors": digest("committed, never included")}
    statement = dict(policy=policy, parent=parent, kind=kind, slot=slot, result=digest(result),
                     generation=0, education=digest(None))
    proof = dict(statement=statement, signature=sign(load_identity(p.lab.keys[0]), BALLOT, statement))
    return address, dict(ballot=proof, result=result, evidence=[])


def envelope(address, record):
    return canonical_json(dict(address=address, record=record, domain=hints.CONTROL_QUERY)).decode()


def test_public_signed_messages_and_ballots_have_no_membership_side_effects(pair):
    p = pair
    s, r = p.sender, p.receiver
    address = digest("public")
    signed = message(p, address, {"proof": "approved"})
    actual = deepcopy(signed)
    s.remember_control(address, signed)
    signed["body"]["value"]["proof"] = "locally mutated"
    vote_address, vote = ballot(p)
    s.remember_control(vote_address, vote)
    r.set_ticket("this would be a checkpoint ticket")
    with p.provide():
        assert r.control_hint(p.client, "provider", address) == actual
        assert r.control_hint(p.client, "provider", vote_address) == vote
        s.finish_parent()
        assert r.control_hint(p.client, "provider", vote_address) == vote
        assert r.control_hint(p.client, "provider", digest("unknown")) is None
    assert all(raw == hints.CONTROL_QUERY for author, _, raw in p.sent if author == "reader")
    assert all(kind in ("inventory", "inventory_response") for _, kind, _ in p.sent)
    assert not r.pending and not r._hints and not s.authorized
    s.handle(event("reader", address))
    s.handle(event("reader", address, '["payload.safetensors",0]', kind="chunk_request"))
    assert s.requests.empty()
    vote["result"]["tensors"] = digest("altered")
    with pytest.raises(ValueError):
        s.remember_control(vote_address, vote)
    with pytest.raises(ValueError):
        s.remember_control(vote_address, actual)
    with pytest.raises(ValueError):
        s.remember_control(address, signed)


def test_control_queries_cannot_read_private_inventory_or_invoke_ticket_verification(pair, tmp_path):
    p = pair
    s, r = p.sender, p.receiver
    seed = p.lab.active["model_id"]
    s._advertise(p.lab.seed, p.lab.active)
    file = tmp_path / "secret-update"
    file.write_bytes(b"private")
    artifact = s.offer(file, {"reader"})["id"]
    s.allow_checkpoint({"reader"})
    s.set_verifier(lambda *args: pytest.fail("hint invoked checkpoint verifier"))
    with p.provide():
        for target in (seed, artifact):
            assert r.control_hint(p.client, "provider", target) is None
            assert p.sent[-1] == ("provider", "inventory_response", "")
            # An authorized reader can still make a *normal* private request.
            assert r._pull(p.client, "provider", target, "inventory") == canonical_json(
                s.served[target]["inventory"]).decode()
            s.handle(event("stranger", target, hints.CONTROL_QUERY, kind="chunk_request"))
            assert s.requests.empty()
            with pytest.raises(PermissionError):
                s._available("reader", target, "inventory", hints.CONTROL_QUERY)
        # Even a key collision cannot make the hint API return the checkpoint inventory.
        public = message(p, seed, "public")
        s.remember_control(seed, public)
        assert r.control_hint(p.client, "provider", seed) == public
        assert "model.safetensors" in r._pull(p.client, "provider", seed, "inventory")
    with pytest.raises(ValueError):
        r.set_ticket(hints.CONTROL_QUERY)
    with pytest.raises(ValueError):
        s.remember_control(artifact, s.served[artifact]["inventory"])


def test_fifo_expiration_and_utf8_limit(pair, monkeypatch):
    s, r = pair.sender, pair.receiver
    for i in range(hints.HINT_LIMIT + 1):
        key = digest(i)
        s.remember_control(key, message(pair, key, i))
    assert len(s._hints) == hints.HINT_LIMIT
    with pair.provide():
        assert r.control_hint(pair.client, "provider", digest(0)) is None
        assert r.control_hint(pair.client, "provider", digest(1)) == message(pair, digest(1), 1)
        monkeypatch.setattr(hints, "HINT_TTL", 0)
        s.remember_control(key, message(pair, key, 0))
        assert r.control_hint(pair.client, "provider", key) is None
    exact = hints.CONTROL_BYTES - len(canonical_json(message(pair, key, "")))
    s.remember_control(key, message(pair, key, "a" * exact))
    with pytest.raises(ValueError, match="oversized"):
        s.remember_control(key, message(pair, key, "é" * (exact // 2 + 1)))


def test_response_binding_domain_signature_and_size(pair):
    r = pair.receiver
    address = digest("queried")
    valid = message(pair, address, {"result": 2})
    wrong = message(pair, address, {"result": 1})
    raw = envelope(address, valid)

    def call(operation, *, remote_agent_pubkey, message):
        assert operation == "checkpoint-message" and remote_agent_pubkey == "provider"
        def respond(author="provider", **changes):
            reply = {**message, "kind": "inventory_response", "payload": envelope(address, wrong), **changes}
            r.handle({"from_agent": author, "message": reply})
        respond("another-author")
        respond(model_id=digest("wrong target"))
        respond(kind="chunk_response")
        respond(request_id="f"*32)
        respond(payload=raw)

    client = SimpleNamespace(call=call)
    assert r.control_hint(client, "provider", address) == valid
    invalid = deepcopy(valid)
    invalid["signature"] = "0"*192
    for raw in ("{}", "invalid", envelope(address, invalid), envelope(digest("different address"), valid),
                envelope(address, message(pair, address, "a"*hints.CONTROL_BYTES)),
                envelope(address, valid).replace(hints.CONTROL_QUERY, "other-domain")):
        assert r.control_hint(client, "provider", address) is None
    assert not r.pending


def test_overall_timeout_covers_conductor_send_and_missing_reply(pair, monkeypatch):
    r = pair.receiver
    r.timeout = 70
    monkeypatch.setattr(hints, "HINT_TIMEOUT", .04)
    release = threading.Event()
    started = time.monotonic()
    try:
        for call in (lambda *a, **k: release.wait(5), lambda *a, **k: None):
            assert r.control_hint(SimpleNamespace(call=call), "provider", digest("absent")) is None
        assert time.monotonic() - started < 1 and not r.pending and r.timeout == 70
    finally:
        release.set()


def test_public_flood_does_not_consume_checkpoint_queue(pair, monkeypatch):
    s = pair.sender
    seed = pair.lab.active["model_id"]
    s._advertise(pair.lab.seed, pair.lab.active)
    s.allow_checkpoint({"known"})
    monkeypatch.setattr(hints.time, "monotonic", lambda: s._hint_time)
    for i in range(128):
        s.handle(event(f"reader-{i}", seed, hints.CONTROL_QUERY))
        if i < 8:
            s._hint_requests.get_nowait()
    assert s._hint_requests.empty() and s.requests.empty()
    s.handle(event("known", seed))
    assert s.requests.get_nowait()[0] == "known"
    s._hint_credit = 8
    for _ in range(8):
        s.handle(event("reader", seed, hints.CONTROL_QUERY))
    assert s._hint_requests.qsize() == 4 and s.requests.empty()
