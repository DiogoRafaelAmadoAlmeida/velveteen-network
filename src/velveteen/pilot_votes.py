"""Opt-in schema 2 decisions over the original hApp's Holochain transfer calls.

The reserved chunk ID is never a submitted model update. Both sides authenticate
the current Holochain caller. Only a response to an outstanding request can
contribute a signed record, and a node only serves its own durable decisions.
"""
import base64
from collections import deque
from contextlib import closing
import json
import math
from pathlib import Path
import queue
import re
import secrets
import sqlite3
import threading
import time

from cryptography.exceptions import InvalidSignature

from .dataset import canonical_json, sha256_bytes
from .enrollment import digest
from .generations import _id, verify_approval_signature, verify_approvals
from .identity import agent_id_from_public_key
from .rounds import read_inventories
from .synchronization import IDENTITY_FIELDS, SyncPolicy

DOMAIN = "velveteen-pilot-votes-v1"
TARGET = "sha256:" + sha256_bytes(DOMAIN.encode())
MAX_FRAME = 32 * 1024
PHASES = ("inventory", "reconciliation", "approval")
FIELDS = {"domain", "kind", "policy", "parent", "generation", "sender", "recipient", "request"}


def _binding(profiles, agent):
    """The peer loop supplies the output of the signed, ambiguity-checking _profile_map."""
    row = profiles.get(agent)
    if not row:
        return None
    try:
        key, expires = row["holochain_agent_pubkey"], row["expires_at_unix_seconds"]
        if (row["agent_id"] == agent and agent_id_from_public_key(bytes.fromhex(row["signing_public_key"])) == agent
                and isinstance(key, str) and 0 < len(key) <= 256
                and type(expires) is int and expires > time.time()):
            return key, expires
    except (ValueError, KeyError, TypeError):
        pass
    return None


def _phase(policy, parent, signer, author, envelope):
    """Verify one party independently. The final pair still passes verify_approvals."""
    if not isinstance(envelope, dict) or len(canonical_json(envelope)) > 16384:
        raise ValueError("invalid or oversized pilot vote")
    signed = envelope.get("approval", envelope)
    if (not isinstance(signed, dict) or not re.fullmatch("[0-9a-f]{64}", signed.get("public_key", ""))
            or not re.fullmatch("[0-9a-f]{128}", signed.get("signature", ""))):
        raise ValueError("invalid pilot signer encoding")
    for phase in PHASES[:2]:
        if set(envelope) == {phase, "signature", "public_key"}:
            row = {"author": author, "envelope_json": canonical_json(envelope).decode()}
            profiles = {signer: {"holochain_agent_pubkey": author}}
            known = read_inventories([row], parent["model_id"], profiles, policy.members, policy.rounds, phase=phase)
            if (signer not in known or set(envelope[phase]) != {"parent", "policy", "accepted"}
                    or canonical_json(envelope[phase]["policy"]) != canonical_json(policy.rounds.export())):
                raise ValueError("invalid signed pilot inventory")
            return phase
    if set(envelope) != {"manifest", "approval"}:
        raise ValueError("unexpected pilot vote")
    manifest, vote = envelope["manifest"], envelope["approval"]
    policy.check_manifest(manifest, parent)
    if (set(manifest) != {*IDENTITY_FIELDS, "model_id", "policy", "round_policy", "generation",
                          "evaluation_dataset_ids", "aggregation", "contributors"}
            or any(set(c) != {"agent_id", "contribution_id"} for c in manifest["contributors"])
            or canonical_json(manifest["round_policy"]) != canonical_json(policy.rounds.export())
            or set(vote) != {"public_key", "signature", "losses", "individual"}
            or verify_approval_signature(manifest, vote) != signer
            or not isinstance(vote["individual"], dict)
            or set(vote["individual"]) != {row["contribution_id"] for row in manifest["contributors"]}):
        raise ValueError("invalid pilot approval or incomplete individual evidence")
    for losses in [vote["losses"], *vote["individual"].values()]:
        if not isinstance(losses, list) or len(losses) != len(policy.evaluation_datasets):
            raise ValueError("missing pilot holdouts")
        for i, row in enumerate(losses):
            before, after = row["parent_loss"], row["candidate_loss"]
            if (set(row) != {"dataset_id", "parent_loss", "candidate_loss"}
                    or row["dataset_id"] != policy.evaluation_datasets[i]
                    or not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in (before, after))
                    or before - after < (policy.rounds.min_improvement if i == 0 else 0)):
                raise ValueError("failed pilot loss gate")
    return "approval"


class PilotVotes:
    """One private journal and bounded listener queue per pinned validator."""

    def __init__(self, root: Path, policy: SyncPolicy, own_id: str):
        if not policy.rounds or policy.education or own_id not in policy.members:
            raise ValueError("a pinned schema 2 validator is required")
        self.policy = SyncPolicy.parse(json.loads(canonical_json(policy.export())))
        self.pin, self.own = digest(self.policy.export()), own_id
        self.other, = self.policy.members - {own_id}
        root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.path = root / (digest([DOMAIN, self.pin, own_id])[7:] + ".sqlite3")
        if root.is_symlink() or self.path.is_symlink():
            raise ValueError("unsafe pilot vote store")
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS votes (
                parent TEXT, voter TEXT, phase TEXT, height INTEGER, author TEXT,
                document TEXT, conflict INTEGER DEFAULT 0, PRIMARY KEY(parent, voter, phase))""")
        self._lock = threading.Lock()
        self._queue = queue.Queue(8)
        self._stop = threading.Event()
        self._pending, self._served = {}, deque(maxlen=32)
        self._parent = self._peer = self._client = self._thread = None
        self._expires = 0

    def start(self, client):
        if self._client is not None or self._stop.is_set():
            raise ValueError("pilot vote handler already started or closed")
        self._local = client.local_agent_pubkey()
        self._client = client
        self._thread = threading.Thread(target=self._run, name="velveteen-pilot-votes", daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def update(self, profiles: dict, parent: dict):
        """Only the verified registry supplies a selected parent. Never trust a wire head."""
        selected = self._position(parent)
        own, remote = _binding(profiles, self.own), _binding(profiles, self.other)
        peer, expires = None, 0
        if own and remote and own[0] == self._local and remote[0] != self._local:
            peer, expires = remote[0], min(own[1], remote[1])
        with self._lock:
            if self._parent != selected or self._peer != peer:
                self._pending.clear()
            self._parent, self._peer, self._expires = selected, peer, expires

    def _position(self, obj):
        parent, height = obj["model_id"], obj["generation"]
        if (not _id(parent) or type(height) is not int or not 0 <= height < 2**63
                or (height == 0) != (parent == self.policy.seed["model_id"])):
            raise ValueError("invalid pilot parent")
        return {"model_id": parent, "generation": height}

    def _remote(self):
        return self._peer if time.time() < self._expires and not self._stop.is_set() else None

    def _save(self, parent, signer, author, envelopes):
        # Validate all phases before storing any. Never overwrite an earlier
        # statement, even if the signer equivocates across process restarts.
        checked = {}
        for envelope in envelopes:
            phase = _phase(self.policy, parent, signer, author, envelope)
            if phase in checked:
                raise ValueError("duplicate pilot vote phase")
            checked[phase] = canonical_json(envelope).decode()
        with closing(sqlite3.connect(self.path)) as db, db:
            for phase, document in checked.items():
                db.execute("""INSERT INTO votes(parent,voter,phase,height,author,document) VALUES(?,?,?,?,?,?)
                    ON CONFLICT(parent,voter,phase) DO UPDATE SET author=excluded.author,
                    conflict=(conflict OR document<>excluded.document OR height<>excluded.height)""",
                           (parent["model_id"], signer, phase, parent["generation"], author, document))

    def _read(self, parent, signer, author):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("""SELECT phase,height,author,document,conflict FROM votes
                                 WHERE parent=? AND voter=? LIMIT 4""", (parent["model_id"], signer)).fetchall()
        result = {}
        for phase, height, source, document, conflict in rows:
            if conflict or height != parent["generation"]:
                raise ValueError("conflicting signed pilot decisions")
            if author != source:
                continue
            envelope = json.loads(document)
            if _phase(self.policy, parent, signer, author, envelope) != phase:
                raise ValueError("incorrect stored pilot phase")
            result[phase] = envelope
        return result

    def rows(self) -> list[dict]:
        with self._lock:
            parent, peer = self._parent, self._remote()
        if not peer:
            return []
        remote = self._read(parent, self.other, peer)
        if "approval" in remote:
            local = self._read(parent, self.own, self._local).get("approval")
            if local:
                if canonical_json(local["manifest"]) != canonical_json(remote["approval"]["manifest"]):
                    raise ValueError("validators signed conflicting pilot manifests")
                verify_approvals(local["manifest"], [local["approval"], remote["approval"]["approval"]],
                                 set(self.policy.members))
        return [{"author": peer, "envelope_json": canonical_json(remote[p]).decode()}
                for p in PHASES if p in remote]

    def exchange(self, client, envelope: dict) -> list[dict]:
        """Persist a locally evaluated decision. Only a peer request can send it."""
        if client is not self._client or self._stop.is_set() or self._parent is None:
            raise ValueError("no active pilot vote channel")
        parent = self._parent
        self._save(parent, self.own, self._local, [envelope])
        self._read(parent, self.own, self._local)
        return self.rows()

    def pending_approval(self):
        """Only decisions already made available for exchange can finish after Stop."""
        return self._read(self._parent, self.own, self._local).get("approval")

    def _frame(self, kind, parent, request, **fields):
        return dict(domain=DOMAIN, policy=self.pin, kind=kind, parent=parent["model_id"],
                    generation=parent["generation"], sender=self.own, recipient=self.other,
                    request=request, **fields)

    def poll(self, client):
        """Request every available phase once. Lost or busy peers can be retried next poll."""
        with self._lock:
            peer, parent, now = self._remote(), self._parent, time.monotonic()
            if not peer or client is not self._client:
                return
            self._pending = {k: v for k, v in self._pending.items() if v > now}
            if len(self._pending) >= 8:
                return
            request = secrets.token_hex(16)
            try:
                self._queue.put_nowait((peer, self._frame("request", parent, request)))
            except queue.Full:
                return
            self._pending[request] = now + 90

    def handle(self, event: dict) -> bool:
        """Consume only reserved control traffic. No disk, crypto or conductor calls here."""
        if not isinstance(event, dict):
            return False
        signal = event.get("signal") if event.get("event") == "transfer" else event
        if not isinstance(signal, dict) or signal.get("contribution_id") != TARGET:
            return False
        peer, payload = event.get("from_agent"), signal.get("bytes")
        if (event.get("event") == "transfer" and signal.get("type") == "chunk"
                and type(signal.get("chunk_index")) is int and signal["chunk_index"] == 0
                and type(signal.get("total_chunks")) is int and signal["total_chunks"] == 1
                and isinstance(payload, str) and 0 < len(payload) <= 4 * ((MAX_FRAME + 2) // 3)
                and peer and peer == self._remote()):
            try:
                self._queue.put_nowait((peer, payload))
            except queue.Full:
                pass
        return True

    def _send(self, peer, frame):
        raw = canonical_json(frame)
        if len(raw) <= MAX_FRAME and peer == self._remote():
            self._client.call("pilot-vote-v1", remote_agent_pubkey=peer,
                              contribution_id=TARGET, frame_json=raw.decode())

    def _receive(self, peer, payload):
        raw = base64.b64decode(payload, validate=True)
        if len(raw) > MAX_FRAME:
            return
        frame = json.loads(raw)
        if (not isinstance(frame, dict) or canonical_json(frame) != raw or frame.get("domain") != DOMAIN
                or frame.get("policy") != self.pin or frame.get("sender") != self.other
                or frame.get("recipient") != self.own or not re.fullmatch("[0-9a-f]{32}", frame["request"])):
            return
        parent = self._position({"model_id": frame["parent"], "generation": frame["generation"]})
        request = frame["request"]
        if frame["kind"] == "request" and set(frame) == FIELDS:
            if request in self._served:
                return
            self._served.append(request)
            stored = self._read(parent, self.own, self._local)
            if stored:
                self._send(peer, self._frame("response", parent, request,
                                             envelopes=[stored[k] for k in PHASES if k in stored]))
        elif frame["kind"] == "response" and set(frame) == FIELDS | {"envelopes"}:
            with self._lock:
                if (peer != self._remote() or parent != self._parent
                        or self._pending.pop(request, 0) <= time.monotonic()):
                    return
            envelopes = frame["envelopes"]
            if isinstance(envelopes, list) and 1 <= len(envelopes) <= len(PHASES):
                self._save(parent, self.other, peer, envelopes)

    def _run(self):
        while not self._stop.is_set():
            try:
                peer, task = self._queue.get(timeout=.25)
            except queue.Empty:
                continue
            try:
                if peer != self._remote():
                    continue
                if isinstance(task, dict):
                    with self._lock:
                        if self._pending.get(task["request"], 0) <= time.monotonic():
                            continue
                    self._send(peer, task)
                else:
                    self._receive(peer, task)
            except (InvalidSignature, ValueError, TypeError, KeyError, OverflowError, RecursionError,
                    RuntimeError, OSError, sqlite3.Error):
                # A malformed response, local I/O problem or lost call grants
                # no authority. The ordinary poll can issue a fresh request.
                continue
            finally:
                self._queue.task_done()
