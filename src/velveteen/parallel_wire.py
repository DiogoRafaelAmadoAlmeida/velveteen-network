"""Bounded RPC over the synchronization hApp's authenticated checkpoint signals.

A process nonce is learned on first contact. Every subsequent request must
address that nonce, so a restart invalidates old signed requests. Within a
process, keep replay markers for the entire freshness window even if the
corresponding reply bytes have already been evicted.
"""
from __future__ import annotations

import base64
from collections import OrderedDict
from dataclasses import dataclass, field
import json
import math
import queue
import re
import secrets
import threading
import time

from cryptography.exceptions import InvalidSignature

from .dataset import canonical_json, sha256_bytes
from .identity import agent_id_from_public_key, load_identity, public_key_bytes, verify_signature
from .peer_transport import _is_hex, _profile_map

DOMAIN = b"velveteen-parallel-rpc-v1\n"
ADDRESS = "sha256:" + sha256_bytes(DOMAIN)
CHUNK = 240 * 1024  # base64 plus signed headers fit the zome's 350 KiB chunk_response
MAX_DATA = 64 * 1024**2
MAX_META = 64 * 1024
MAX_AGE = 300
SKEW = 15
MAX_RETRIES = 3
MAX_SEEN = 65_536
OP = re.compile(r"[a-zA-Z0-9._/-]{1,64}")
FIELDS = {"sender", "recipient", "author", "destination", "session", "target", "request_id",
          "op", "kind", "created", "size", "sha256", "index", "attempt", "chunk", "signature"}


def _metadata(meta):
    if not isinstance(meta, dict):
        raise ValueError("RPC metadata must be a JSON object")
    raw = json.dumps(meta, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) > MAX_META:
        raise ValueError("oversized RPC metadata")
    return raw


def _pack(meta, data, limit):
    if not isinstance(data, bytes) or len(data) > limit:
        raise ValueError("invalid or oversized RPC data")
    return _metadata(meta) + b"\n" + data


def _unpack(body, limit):
    cut = body.find(b"\n", 0, MAX_META + 1)
    if cut < 0 or len(body) - cut - 1 > limit:
        raise ValueError("invalid RPC body length")
    meta = json.loads(body[:cut])
    if _metadata(meta) != body[:cut]:
        raise ValueError("noncanonical RPC metadata")
    return meta, body[cut + 1:]


@dataclass
class _Call:
    peer: str
    author: str
    op: str
    target: str
    ready: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)
    result: tuple | None = None


@dataclass
class _Assembly:
    header: dict
    parts: dict = field(default_factory=dict)


@dataclass
class _Reply:
    request: dict
    header: dict
    body: bytes
    attempt: int


class Wire:
    """One listener, one serialized sender and one bounded handler per local participant."""

    def __init__(self, client, identity_path, handler, *, timeout=90.0, retries=2, max_bytes=MAX_DATA):
        if (type(timeout) not in (int, float) or not 0 < timeout <= MAX_AGE or not math.isfinite(timeout)
                or type(retries) is not int or not 0 <= retries <= MAX_RETRIES
                or type(max_bytes) is not int or not 1 <= max_bytes <= MAX_DATA):
            raise ValueError("invalid RPC limits")
        self.client, self.handler = client, handler
        self.timeout, self.retries, self.max_bytes = timeout, retries, max_bytes
        self._key = load_identity(identity_path)
        self.agent_id = agent_id_from_public_key(public_key_bytes(self._key))
        self._local = client.local_agent_pubkey()
        self._session = secrets.token_hex(16)
        self._profiles, self._sessions = {}, {}
        self._pending, self._parts = {}, {}
        self._seen, self._cache = OrderedDict(), OrderedDict()
        self._outbox, self._work = queue.Queue(16), queue.Queue(4)
        self._presence = queue.Queue(16)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._listener = None
        self._threads = []

    def refresh(self):
        profiles = _profile_map(self.client.list_peer_profiles())
        with self._lock:
            self._profiles = profiles
            self._sessions = {peer: nonce for peer, nonce in self._sessions.items() if peer in profiles}
            if profiles.get(self.agent_id, {}).get("holochain_agent_pubkey") != self._local:
                self._profiles = {}
                raise ValueError("RPC requires a valid local profile bound to this conductor")
        return {key: row.copy() for key, row in profiles.items()}

    def _peer(self, agent):
        profiles = self._profiles
        now = time.time()
        row = profiles.get(agent)
        if (not row or row["holochain_agent_pubkey"] == self._local
                or row["expires_at_unix_seconds"] <= now
                or profiles.get(self.agent_id, {}).get("expires_at_unix_seconds", 0) <= now):
            raise ValueError("unknown or expired RPC peer")
        return row

    def start(self):
        if self._threads or self._stop.is_set():
            raise RuntimeError("RPC listener already started or closed")
        self.refresh()
        self._listener = self.client.start_transfer_signal_listener()
        for target in (self._read, self._send, self._serve):
            thread = threading.Thread(target=target, name=f"velveteen-rpc{target.__name__}", daemon=True)
            self._threads.append(thread)
            thread.start()
        return self

    @staticmethod
    def _shutdown(process):
        process.terminate()
        try:
            process.wait(timeout=5)
        except Exception:
            process.kill()
            process.wait(timeout=5)
        process.stdout.close()

    def close(self):
        self._stop.set()
        with self._lock:
            for pending in self._pending.values():
                pending.ready.set()
                pending.done.set()
            process, self._listener = self._listener, None
        if process is not None:
            process.terminate()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2)
        if process is not None:
            self._shutdown(process)

    def _header(self, peer, author, session, rid, op, kind, body):
        return dict(sender=self.agent_id, recipient=peer, author=self._local, destination=author,
                    session=self._session, target=session, request_id=rid, op=op, kind=kind,
                    created=int(time.time()), size=len(body), sha256=sha256_bytes(body))

    def _reply(self, header, kind, body=b""):
        return self._header(header["sender"], header["author"], header["session"],
                            header["request_id"], header["op"], kind, body)

    def call(self, agent_id: str, op: str, meta: dict, data: bytes = b"", *,
             timeout: float | None = None) -> tuple[dict, bytes]:
        if timeout is not None and (type(timeout) not in (int, float) or not 0 < timeout or not math.isfinite(timeout)):
            raise ValueError("invalid RPC timeout")
        if not isinstance(op, str) or not OP.fullmatch(op):
            raise ValueError("invalid RPC operation")
        body = _pack(meta, data, self.max_bytes)
        rid = secrets.token_hex(16)
        budget = self.timeout if timeout is None else min(self.timeout, timeout)
        deadline = time.monotonic() + budget
        with self._lock:
            if self._listener is None or self._stop.is_set() or len(self._pending) >= 8:
                raise RuntimeError("RPC listener unavailable or busy")
            author = self._peer(agent_id)["holochain_agent_pubkey"]
            pending = _Call(agent_id, author, op, self._sessions.get(agent_id, ""))
            self._pending[rid] = pending

        def exchange(kind, content, event):
            header = self._header(agent_id, author, pending.target, rid, op, kind, content)
            for attempt in range(self.retries + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._stop.is_set():
                    break
                try:
                    self._enqueue(header, content, attempt, event, deadline)
                except queue.Full:
                    raise RuntimeError("RPC sender busy") from None
                if event.wait(remaining / (self.retries + 1 - attempt)):
                    return
            if self._stop.is_set():
                raise RuntimeError("RPC listener closed")
            raise TimeoutError("Holochain RPC timed out")

        try:
            if not pending.target:
                exchange("hello", b"", pending.ready)
            if not pending.done.is_set():
                exchange("request", body, pending.done)
            if pending.result is None:
                raise RuntimeError("RPC listener closed or remote request rejected")
            return pending.result
        except TimeoutError:
            with self._lock:
                if self._sessions.get(agent_id) == pending.target:
                    self._sessions.pop(agent_id, None)
            raise
        finally:
            pending.done.set()
            pending.ready.set()
            with self._lock:
                self._pending.pop(rid)
                self._parts.pop((agent_id, rid, "reply"), None)

    def _enqueue(self, header, body, attempt, cancel, deadline):
        # A single slow layer can occupy the bridge for an entire heartbeat.
        # Reserve a bounded lane only for one-frame membership and handshakes.
        urgent = len(body) <= CHUNK and (header["op"] == "shared/status"
                                         or header["kind"] in ("hello", "ready"))
        lane = self._presence if urgent else self._outbox
        lane.put_nowait((header, body, attempt, cancel, deadline))

    def _send_presence(self):
        try:
            self._transmit(*self._presence.get_nowait())
        except (queue.Empty, RuntimeError, ValueError, OSError):
            pass

    def _send(self):
        while not self._stop.is_set():
            self._send_presence()
            try:
                self._transmit(*self._outbox.get(timeout=0.025))
            except (queue.Empty, RuntimeError, ValueError, OSError):
                # Delivery is uncertain. Only the caller retries, with the original signed request ID.
                continue

    def _transmit(self, header, body, attempt, cancel, deadline):
        for index, start in enumerate(range(0, max(1, len(body)), CHUNK)):
            if index:
                # At most one control frame per chunk so bulk traffic progresses.
                self._send_presence()
            if self._stop.is_set() or cancel.is_set() or time.monotonic() >= deadline:
                break
            peer = self._peer(header["recipient"])
            if peer["holochain_agent_pubkey"] != header["destination"]:
                break
            frame = dict(header, index=index, attempt=attempt,
                         chunk=base64.b64encode(body[start:start + CHUNK]).decode())
            frame["signature"] = self._key.sign(DOMAIN + canonical_json(frame)).hex()
            message = dict(model_id=ADDRESS, request_id=header["request_id"], kind="chunk_response",
                           payload=canonical_json(frame).decode())
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self.client.send_checkpoint_message(header["destination"], message, timeout=min(45, remaining))

    def _read(self):
        # A local bridge restart must not discard the replay window. Reconnect
        # only the native listener, preserving this participant's session.
        delay = 0.5
        while not self._stop.is_set():
            process = self._listener
            if process is None:
                if self._stop.wait(delay):
                    return
                try:
                    process = self.client.start_transfer_signal_listener()
                except (OSError, RuntimeError):
                    delay = min(30, 2 * delay)
                    continue
                with self._lock:
                    if not self._stop.is_set():
                        self._listener = process
                        delay = 0.5
                        continue
                self._shutdown(process)
                return
            try:
                for line in process.stdout:
                    if self._stop.is_set():
                        return
                    try:
                        event = json.loads(line)
                        if isinstance(event, dict) and event.get("event") == "checkpoint":
                            self._receive(event)
                    except (KeyError, ValueError, TypeError, RecursionError, InvalidSignature, queue.Full):
                        continue
            except OSError:
                pass
            with self._lock:
                if self._stop.is_set():
                    return
                self._listener = None
            self._shutdown(process)

    def _receive(self, event):
        message = event["message"]
        if (not isinstance(message, dict) or message.get("model_id") != ADDRESS
                or message.get("kind") != "chunk_response" or not _is_hex(message.get("request_id"), 32)
                or not isinstance(message.get("payload"), str) or len(message["payload"].encode()) > 350 * 1024):
            return
        h = json.loads(message["payload"])
        if not isinstance(h, dict) or h.keys() != FIELDS:
            return
        peer, rid, kind = h["sender"], h["request_id"], h["kind"]
        profile = self._peer(peer)
        now = time.time()
        if (rid != message["request_id"] or h["recipient"] != self.agent_id
                or h["author"] != event["from_agent"] or h["author"] != profile["holochain_agent_pubkey"]
                or h["destination"] != self._local or not _is_hex(h["session"], 32)
                or (h["target"] != "" if kind == "hello" else not _is_hex(h["target"], 32))
                or kind not in {"hello", "ready", "request", "reply", "error"} or not OP.fullmatch(h["op"])
                or type(h["created"]) is not int or not now - MAX_AGE < h["created"] <= now + SKEW
                or type(h["size"]) is not int or not 0 <= h["size"] <= self.max_bytes + MAX_META + 1
                or (h["size"] == 0) != (kind in {"hello", "ready", "error"})
                or type(h["index"]) is not int or not 0 <= h["index"] * CHUNK < max(1, h["size"])
                or type(h["attempt"]) is not int or not 0 <= h["attempt"] <= MAX_RETRIES
                or not _is_hex(h["sha256"], 64) or not _is_hex(h["signature"], 128)):
            return
        signature = bytes.fromhex(h.pop("signature"))
        verify_signature(bytes.fromhex(profile["signing_public_key"]), signature, DOMAIN + canonical_json(h))
        index, attempt = h.pop("index"), h.pop("attempt")
        chunk = base64.b64decode(h.pop("chunk"), validate=True)
        if (len(chunk) != min(CHUNK, h["size"] - index * CHUNK)
                or not h["size"] and h["sha256"] != sha256_bytes(b"")):
            return
        with self._lock:
            if kind == "hello" or (kind == "request" and h["target"] != self._session):
                if index == 0:
                    self._respond(self._reply(h, "ready"), b"", attempt)
                return
            if h["target"] != self._session:
                return
            if kind != "request":
                p = self._pending.get(rid)
                if not p or (p.peer, p.author, p.op) != (peer, h["author"], h["op"]) or p.done.is_set():
                    return
                if kind == "ready":
                    if p.target and p.target != h["session"]:
                        # Never reissue a possibly executed call against a restarted server.
                        self._sessions.pop(peer, None)
                        p.done.set()
                    else:
                        p.target = self._sessions[peer] = h["session"]
                        p.ready.set()
                    return
                if p.target != h["session"]:
                    return
                if kind == "error":
                    p.done.set()
                    return
            else:
                self._expire(now)
                key = (peer, rid)
                if key in self._seen:
                    cached = self._cache.get(key)
                    if cached and index == 0 and h == cached.request and attempt > cached.attempt:
                        self._respond(cached.header, cached.body, attempt)
                        cached.attempt = attempt
                    return
                if len(self._seen) >= MAX_SEEN:
                    return

            body = self._assemble((peer, rid, kind), h, index, chunk)
            if body is None or sha256_bytes(body) != h["sha256"]:
                return
            meta, data = _unpack(body, self.max_bytes)
            if kind == "reply":
                p.result = meta, data
                p.done.set()
            else:
                self._work.put_nowait((h, meta, data, attempt))
                self._seen[key] = now + MAX_AGE + SKEW
                self._sessions[peer] = h["session"]

    def _expire(self, now):
        while self._seen and next(iter(self._seen.values())) <= now:
            key, _ = self._seen.popitem(last=False)
            self._cache.pop(key, None)
        for key in list(self._parts):
            if self._parts[key].header["created"] <= now - MAX_AGE:
                del self._parts[key]

    def _assemble(self, key, header, index, chunk):
        if header["size"] <= CHUNK:
            return chunk
        assembly = self._parts.get(key)
        if assembly is None:
            reserved = sum(v.header["size"] for v in self._parts.values())
            if len(self._parts) >= 16 or reserved + header["size"] > 2 * (self.max_bytes + MAX_META + 1):
                return None
            self._parts[key] = assembly = _Assembly(header)
        if assembly.header != header:
            return None
        assembly.parts.setdefault(index, chunk)
        if len(assembly.parts) == (header["size"] + CHUNK - 1) // CHUNK:
            del self._parts[key]
            return b"".join(assembly.parts[i] for i in range(len(assembly.parts)))
        return None

    def _respond(self, header, body, attempt):
        self._enqueue(header, body, attempt, self._stop, time.monotonic() + self.timeout)

    def _serve(self):
        while not self._stop.is_set():
            try:
                self._execute(*self._work.get(timeout=0.1))
            except queue.Empty:
                with self._lock:
                    self._expire(time.time())
            except (queue.Full, ValueError):
                continue

    def _execute(self, h, meta, data, attempt):
        peer = h["sender"]
        if (self._peer(peer)["holochain_agent_pubkey"] != h["author"]
                or h["created"] <= time.time() - MAX_AGE or self._stop.is_set()):
            return
        try:
            result, payload = self.handler(peer, h["op"], meta, data)
            body = _pack(result, payload, self.max_bytes)
            reply = self._reply(h, "reply", body)
        except Exception:
            # Do not expose local exceptions, paths or model internals to the caller.
            body = b""
            reply = self._reply(h, "error")
        with self._lock:
            self._cache[peer, h["request_id"]] = _Reply(h, reply, body, attempt)
            while (len(self._cache) > 64
                   or sum(len(c.body) for c in self._cache.values()) > 2 * (self.max_bytes + MAX_META + 1)):
                self._cache.popitem(last=False)
            self._respond(reply, body, attempt)
