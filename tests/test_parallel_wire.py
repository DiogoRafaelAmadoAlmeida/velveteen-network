"""Simulate only the two existing conductor operations, with real Ed25519 signatures."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
import json
import queue
import threading
import time
from unittest.mock import Mock

import pytest

from velveteen.dataset import canonical_json
from velveteen.holochain_bridge import HolochainClient, write_secret_file
from velveteen.identity import create_identity, load_identity
from velveteen.parallel_wire import ADDRESS, CHUNK, DOMAIN, MAX_AGE, MAX_DATA, MAX_META, Wire
from velveteen.peer_transport import _peer_profile


class Listener:
    def __init__(self):
        self.items = queue.Queue()
        self.stdout = iter(self.lines())

    def lines(self):
        yield from iter(self.items.get, None)

    def terminate(self):
        self.items.put(None)

    def wait(self, timeout):
        pass


@dataclass
class Network:
    nodes: dict = field(default_factory=dict)
    records: list = field(default_factory=list)
    sent: list = field(default_factory=list)
    hook: object = None

    def deliver(self, dest, event):
        self.nodes[dest].listener.items.put(json.dumps(event))


class Client:
    def __init__(self, path, network):
        self.key = path.name
        self.path = path
        self.agent_id = create_identity(path)["agent_id"]
        self.net = network
        network.nodes[self.key] = self
        network.records.append(self.record(self.key))

    def record(self, key):
        return {"holochain_agent_pubkey": key,
                "profile": _peer_profile(identity_path=self.path, holochain_agent_pubkey=key)}

    def local_agent_pubkey(self):
        return self.key

    def list_peer_profiles(self):
        return list(self.net.records)

    def start_transfer_signal_listener(self):
        self.listener = Listener()
        return self.listener

    def send_checkpoint_message(self, remote_agent_pubkey, message, *, timeout):
        assert 0 < timeout <= 45
        assert message["kind"] == "chunk_response" and message["model_id"] == ADDRESS
        assert len(message["payload"].encode()) <= 350 * 1024
        assert len(bytes.fromhex(message["request_id"])) == 16
        event = {"event": "checkpoint", "from_agent": self.key, "message": message}
        self.net.sent.append(event)
        if not self.net.hook or not self.net.hook(remote_agent_pubkey, event, frame(event)):
            self.net.deliver(remote_agent_pubkey, event)


def frame(event):
    return json.loads(event["message"]["payload"])


def changed(event, signer=None, **changes):
    header = {**frame(event), **changes}
    if signer:
        header.pop("signature")
        header["signature"] = load_identity(signer.path).sign(DOMAIN + canonical_json(header)).hex()
    return {**event, "message": {**event["message"], "payload": canonical_json(header).decode()}}


@pytest.fixture
def pair(tmp_path):
    network = Network()
    a, b = [Client(tmp_path / name, network) for name in ("alpha", "beta")]
    handled = []

    def echo(sender, op, meta, body):
        handled.append((sender, op, meta))
        return {"source": sender, "op": op, **meta}, body[::-1]

    with ExitStack() as stack:
        def start(client, handler=echo, **kwargs):
            node = Wire(client, client.path, handler, **{"timeout": 5, **kwargs}).start()
            stack.callback(node.close)
            return node

        yield network, a, b, handled, start


def test_multichunk_binary_and_bidirectional_concurrent_interleaving(pair):
    net, a, b, handled, start = pair
    left, right = start(a, timeout=10, retries=0), start(b, timeout=10, retries=0)
    assert set(left.refresh()) == {left.agent_id, right.agent_id}
    binary = bytes(range(256)) * (CHUNK // 128) + b"\0\n"
    held = {}

    def reverse(dest, event, header):
        if header["size"] > CHUNK:
            # Drop no bytes, duplicate the last piece and deliver the first last.
            if header["index"] == 0:
                held[header["request_id"], header["kind"]] = event
                return True
            if header["index"] == 2:
                net.deliver(dest, event)
                net.deliver(dest, held.pop((header["request_id"], header["kind"])))

    net.hook = reverse
    with ThreadPoolExecutor(4) as pool:
        calls = [(src, pool.submit(src.call, dst.agent_id, f"layer_{i}", {"text": "é\n", "i": i}, binary))
                 for i, (src, dst) in enumerate([(left, right), (right, left)] * 2)]
        for i, (src, call) in enumerate(calls):
            assert call.result() == ({"source": src.agent_id, "op": f"layer_{i}", "text": "é\n", "i": i}, binary[::-1])
    assert len(handled) == 4 and not held
    net.sent.clear()
    assert left.call(right.agent_id, "ping", {})[1] == b""
    assert [frame(e)["kind"] for e in net.sent] == ["request", "reply"]


@pytest.mark.parametrize("lost", ["hello", "ready", "request", "reply"])
def test_missing_frame_retries_same_id_without_reexecuting_handler(pair, lost, monkeypatch):
    net, a, b, handled, start = pair
    monkeypatch.setattr("velveteen.parallel_wire.CHUNK", 32)
    left, right = start(a, timeout=4.5), start(b)
    failed = []

    def drop_one(dest, event, header):
        if not failed and header["kind"] == lost and header["index"] == int(lost in {"request", "reply"}):
            failed.append(event)
            return True

    net.hook = drop_one
    data = b"x" * 33
    assert left.call(right.agent_id, "step", {}, data)[1] == data
    assert len(failed) == 1 and len(handled) == 1
    assert len({e["message"]["request_id"] for e in net.sent}) == 1


def test_replay_after_cache_eviction_or_restart_and_wrong_target(pair):
    net, a, b, handled, start = pair
    left, right = start(a), start(b)
    left.call(right.agent_id, "train", {"step": 1})
    original = next(e for e in net.sent if frame(e)["kind"] == "request")
    right._cache.clear()
    net.deliver(b.key, original)
    net.deliver(b.key, changed(original, a, attempt=1))
    left.call(right.agent_id, "barrier", {})
    assert [op for _, op, _ in handled] == ["train", "barrier"]
    right.close()
    replacement = start(b)
    net.deliver(b.key, original)
    with pytest.raises(RuntimeError, match="rejected"):
        left.call(replacement.agent_id, "stale", {})
    left.call(replacement.agent_id, "fresh", {})
    assert [op for _, op, _ in handled] == ["train", "barrier", "fresh"]


def test_bound_profiles_expiry_conflict_and_local_author(pair):
    net, a, b, handled, start = pair
    left, right = start(a), start(b)
    result = left.refresh()
    result[right.agent_id]["holochain_agent_pubkey"] = "forged"
    left.call(right.agent_id, "ping", {})
    assert len(handled) == 1
    net.records.append(b.record("second-conductor"))
    assert right.agent_id not in left.refresh()
    with pytest.raises(ValueError, match="peer"):
        left.call(right.agent_id, "ping", {})
    with pytest.raises(ValueError, match="local profile"):
        right.refresh()
    net.records.pop()
    left.refresh()
    left._profiles[b.agent_id]["expires_at_unix_seconds"] = 0
    with pytest.raises(ValueError, match="peer"):
        left.call(b.agent_id, "ping", {})
    with pytest.raises(ValueError, match="peer"):
        left.call(a.agent_id, "ping", {})


def test_invalid_signatures_malformed_signed_headers_and_hash_are_ignored(pair):
    net, a, b, handled, start = pair
    left, right = start(a), start(b)
    left.call(right.agent_id, "hello", {})
    seen = []

    def try_forgery(dest, event, header):
        if header["kind"] != "request":
            return
        seen.append(event)
        b.listener.items.put("{")
        net.deliver(dest, {**event, "from_agent": "forged"})
        net.deliver(dest, {**event, "message": {**event["message"], "request_id": "f" * 32}})
        net.deliver(dest, {**event, "message": {**event["message"], "model_id": "sha256:" + "f" * 64}})
        net.deliver(dest, changed(event, op="forged"))
        net.deliver(dest, changed(event, b, op="other-signer"))
        for changes in ({"created": int(time.time()) - MAX_AGE}, {"created": int(time.time()) + 600},
                        {"author": "other"}, {"destination": "other"}, {"recipient": a.agent_id},
                        {"size": header["size"] + 1}, {"size": MAX_DATA + MAX_META + 2},
                        {"sha256": "0" * 64}, {"index": True}, {"attempt": False}, {"extra": True},
                        {"chunk": "@!?"}, {"index": 1}, {"signature": "0" * 128, "op": []}):
            net.deliver(dest, changed(event, a, **changes))
        return True

    net.hook = try_forgery
    left.timeout, left.retries = 1.0, 0
    with pytest.raises(TimeoutError):
        left.call(b.agent_id, "ignored", {"type": "x"})
    net.hook = None
    left.timeout = 5
    left.call(b.agent_id, "barrier", {})
    assert len(seen) == 1
    assert [op for _, op, _ in handled] == ["hello", "barrier"]


def test_status_reply_can_pass_between_large_tensor_chunks(pair):
    net, a, b, _, start = pair
    left, right = start(a, retries=0), start(b, retries=0)
    left.call(b.agent_id, "warmup", {})
    first, release = threading.Event(), threading.Event()
    order = []

    def pause(dest, event, header):
        if dest == a.key and header["kind"] == "reply":
            order.append((header["op"], header["index"]))
            if header["op"] == "shared/read" and not header["index"]:
                first.set()
                release.wait(3)

    net.hook = pause
    data = b"x" * (2 * CHUNK)
    with ThreadPoolExecutor(max_workers=2) as threads:
        transfer = threads.submit(left.call, b.agent_id, "shared/read", {}, data)
        assert first.wait(2)
        probe = threads.submit(left.call, b.agent_id, "shared/status", {})
        deadline = time.monotonic() + 2
        while right._presence.empty() and time.monotonic() < deadline:
            time.sleep(.005)
        release.set()
        assert probe.result()[0]["op"] == "shared/status"
        assert transfer.result()[1] == data
    assert order == [("shared/read", 0), ("shared/status", 0), ("shared/read", 1), ("shared/read", 2)]


def test_unsolicited_and_misbound_replies_cannot_satisfy_call(pair):
    net, a, b, handled, start = pair
    left, right = start(a, timeout=1.5, retries=1), start(b)

    def mismatch(dest, event, header):
        if header["kind"] == "reply":
            net.deliver(dest, changed(event, b, op="wrong"))
            net.deliver(dest, changed(event, b, target="0" * 32))
            net.deliver(dest, changed(event, b, session="0" * 32))
            net.deliver(dest, {**event, "from_agent": "other"})
            return True

    net.hook = mismatch
    with pytest.raises(TimeoutError):
        left.call(right.agent_id, "once", {})
    assert len(handled) == 1
    assert len([e for e in net.sent if frame(e)["kind"] == "request"]) == 2


def test_local_and_remote_limits_and_failure_redaction(pair):
    net, a, b, _, start = pair

    def broken(sender, op, meta, body):
        if op == "boom":
            raise ValueError("private-local-details")
        return {}, b"larger-than-limit"

    for option in ({"timeout": float("inf")}, {"timeout": 0}, {"retries": True}, {"retries": 4},
                   {"max_bytes": MAX_DATA + 1}, {"max_bytes": 0}):
        with pytest.raises(ValueError, match="limits"):
            Wire(a, a.path, broken, **option)
    left, right = start(a, max_bytes=8), start(b, broken, max_bytes=8)
    for op, meta, data in [("", {}, b""), ("a", [], b""), ("a", {"x": float("nan")}, b""),
                           ("a", {"x": "m" * MAX_META}, b""), ("a", {}, b"123456789")]:
        with pytest.raises(ValueError):
            left.call(right.agent_id, op, meta, data)
    assert not net.sent
    for op in ("boom", "oversize"):
        with pytest.raises(RuntimeError, match="rejected"):
            left.call(right.agent_id, op, {})
    assert "private-local-details" not in json.dumps(net.sent)


def test_close_interrupts_caller_even_when_local_bridge_is_busy(pair):
    net, a, b, _, start = pair
    left, right = start(a, timeout=10), start(b)
    entered, release = threading.Event(), threading.Event()

    def stall(dest, event, header):
        entered.set()
        release.wait(5)
        return True

    net.hook = stall
    with ThreadPoolExecutor(2) as pool:
        result = pool.submit(left.call, right.agent_id, "wait", {})
        assert entered.wait(1)
        closing = pool.submit(left.close)
        try:
            with pytest.raises(RuntimeError, match="closed"):
                result.result(timeout=1)
        finally:
            release.set()
        closing.result()
    with pytest.raises(RuntimeError):
        left.start()


def test_checkpoint_send_bounds_the_persistent_session_and_does_not_change_zome_input(tmp_path):
    token = tmp_path / "test.token"
    write_secret_file(token, "dGVzdA==")
    client = HolochainClient(admin_url="unused", app_url="unused", token_file=token, checkpoint_sync=True)
    client.session = Mock()
    message = {"request_id": "a" * 32, "model_id": ADDRESS, "kind": "chunk_response", "payload": "test"}
    client.send_checkpoint_message("author", message, timeout=0.25)
    config, request = client.session.request.call_args.args
    assert request == {"operation": "checkpoint-message", "remote_agent_pubkey": "author", "message": message}
    assert config["signing_credentials_file"].endswith(".checkpoint-signing.token")
    assert client.session.request.call_args.kwargs == {"timeout": 0.25}
    client.session.request.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        client.send_checkpoint_message("author", message, timeout=0.25)
    assert client.session.request.call_count == 2  # no hidden replay
    for timeout in (0, 60):
        with pytest.raises(ValueError):
            client.send_checkpoint_message("author", message, timeout=timeout)


def test_listener_reconnect_preserves_replay_markers(pair):
    net, a, b, handled, start = pair
    left, right = start(a), start(b)
    left.call(right.agent_id, "before", {})
    request = next(event for event in net.sent if frame(event)["kind"] == "request")
    previous = b.listener
    previous.terminate()
    deadline = time.monotonic() + 3
    while b.listener is previous and time.monotonic() < deadline:
        time.sleep(0.05)
    assert b.listener is not previous
    net.deliver(b.key, request)
    left.call(right.agent_id, "after", {})
    assert [op for _, op, _ in handled] == ["before", "after"]


def test_per_call_timeout_can_shorten_but_never_raise_the_local_limit(pair, monkeypatch):
    net, a, b, _, start = pair
    left, right = start(a, timeout=5), start(b)
    budgets = []
    send = a.send_checkpoint_message

    def timed(author, message, *, timeout):
        budgets.append(timeout)
        send(author, message, timeout=timeout)

    monkeypatch.setattr(a, "send_checkpoint_message", timed)
    left.call(right.agent_id, "discover", {}, timeout=2.0)
    assert budgets and all(0 < t <= 2 for t in budgets)
    budgets.clear()
    left.call(right.agent_id, "longer", {}, timeout=60)
    assert budgets and all(0 < t <= 5 for t in budgets)
    for invalid in (0, -1, True, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="timeout"):
            left.call(right.agent_id, "invalid", {}, timeout=invalid)
    assert left.timeout == 5


def test_partial_requests_reserve_at_most_two_full_messages_and_expire(pair, monkeypatch):
    net, a, b, handled, start = pair
    monkeypatch.setattr("velveteen.parallel_wire.CHUNK", 32)
    left, right = start(a), start(b, max_bytes=1024)
    left.call(right.agent_id, "echo", {}, b"x" * 64)
    first = next(event for event in net.sent if frame(event)["kind"] == "request")
    for number in range(10):
        rid = f"{number:032x}"
        partial = changed(first, a, request_id=rid, size=right.max_bytes + MAX_META + 1)
        partial["message"]["request_id"] = rid
        right._receive(partial)
    with right._lock:
        assert len(right._parts) == 2 and len(right._cache) == len(right._seen) == 1
        right._expire(time.time() + 2 * MAX_AGE)
        assert not right._parts and not right._cache and not right._seen
    assert len(handled) == 1
