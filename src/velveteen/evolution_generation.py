"""Report the highest published generation among reachable evolution authors.

This is a signed author's statement about one indexed seed-relative update.
It never activates a model or gives a peer's evaluation any local authority.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time

from . import enrollment as en
from .dataset import canonical_json
from .evolution import address
from .generations import _id
from .identity import load_identity

DOMAIN = "velveteen-evolution-generation-v1"
TARGET = "sha256:" + hashlib.sha256(DOMAIN.encode()).hexdigest()
RECEIPT = ".evolution-generation-v1.json"
MAX_FRAME = 2048
MAX_BATCH = 16
MAX_INBOX = 128
MAX_RECOVERY = 8
MAX_LEASE = 86_400
ERRORS = (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError, RuntimeError)


def _claim(head, model, cid, delta):
    return dict(agent=head.agent, seed=head.seed["model_id"], checkpoint=model["checkpoint_id"],
                generation=model["generation"], contribution=cid, update="sha256:" + delta)


def _record(head, shared, active, cid, delta):
    _save(head, shared, [_claim(head, active, cid, delta)])


def _save(head, shared, candidates):
    root = Path(shared).expanduser()
    if root.is_symlink() or not root.is_dir():
        return
    data = dict(body=candidates[0], fallbacks=candidates[1:])
    data["signature"] = en.sign(load_identity(head.identity), DOMAIN + "/receipt", data)
    # Local handoff to the serving peer. Crash recovery can reconstruct it from
    # already retained updates, without publishing or modifying a checkpoint.
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(canonical_json(data))
            stream.close()
            os.replace(temporary, root / RECEIPT)
        finally:
            temporary.unlink(missing_ok=True)


def restore_receipt(head, shared):
    """Connected dashboard startup only. Match a retained, signed update locally."""
    from .peer_transport import _bundle_manifest, MAX_SHARED_BUNDLES

    try:
        root = Path(shared).expanduser()
        if root.is_symlink() or not root.is_dir():
            return
        # read() verifies every signed event and its predecessor. A later
        # private lesson, merge or rollback need not be the latest publication.
        trained = {event["body"]["model"]["checkpoint_id"]: (index, event["body"]["model"])
                   for index, event in enumerate(head.read()["history"]) if event["body"]["action"] == "train"}
        if not trained:
            return
        matches, scanned = [], 0
        for path in root.iterdir():
            if not _id("sha256:" + path.name):
                continue
            scanned += 1
            if scanned > MAX_SHARED_BUNDLES:
                return
            try:
                m = _bundle_manifest(path, verify_delta=False)
                if (m["agent_id"] == head.agent and m["parent_checkpoint_id"] == address(head.seed)
                        and m["tokenizer_id"] == head.seed["tokenizer_id"]
                        and m["architecture_version"] == head.seed["architecture"]["architecture_version"]
                        and m["local_checkpoint_id"] in trained and m["contribution_id"] == "sha256:" + path.name):
                    index, model = trained[m["local_checkpoint_id"]]
                    matches.append((index, path, model, m))
            except ERRORS:
                continue
        # Registration precedes the DHT write. Keep bounded alternatives on
        # this machine so an interrupted upload cannot mask its predecessor.
        # Only a single matching indexed publication may leave this machine.
        candidates = []
        for _, path, model, m in sorted(matches, reverse=True)[:MAX_RECOVERY]:
            try:
                if m != _bundle_manifest(path, verify_delta=True):
                    continue
                head._verify(model)
                candidates.append(_claim(head, model, m["contribution_id"], m["delta_sha256"]))
            except ERRORS:
                continue
        if candidates:
            _save(head, root, candidates)
    except ERRORS:
        pass  # A missing receipt never blocks chat, recovery or a later publication.


class GenerationReports:
    """One bounded frame per sender, refreshed independently of training."""

    def __init__(self, seed, own, identity, shared, interval):
        self.seed, self.own, self.key = seed, own, identity
        self.path = Path(shared).expanduser() / RECEIPT
        self.interval = interval
        self.lock = threading.Lock()
        self.pending, self.reports = {}, {}
        self.previous, self.cursor = set(), 0

    def handle(self, event):
        signal = event.get("signal") if event.get("event") == "transfer" else event
        if not isinstance(signal, dict) or signal.get("contribution_id") != TARGET:
            return False
        source, data = event.get("from_agent"), signal.get("bytes")
        if (event.get("event") == "transfer" and signal.get("type") == "chunk"
                and type(signal.get("chunk_index")) is int and signal["chunk_index"] == 0
                and type(signal.get("total_chunks")) is int and signal["total_chunks"] == 1
                and isinstance(source, str) and 0 < len(source) <= 128
                and isinstance(data, str) and 0 < len(data) <= 4 * ((MAX_FRAME + 2) // 3)):
            # Keep JSON, signatures, disk and outbound calls off the signal reader.
            with self.lock:
                if len(self.pending) < MAX_INBOX or source in self.pending:
                    self.pending[source] = data
        return True

    def _valid(self, body):
        return (isinstance(body, dict)
                and set(body) == {"agent", "seed", "checkpoint", "generation", "contribution", "update"}
                and body["seed"] == self.seed["model_id"]
                and type(body["generation"]) is int and 1 <= body["generation"] <= 2**31 - 1
                and all(_id(body[k]) for k in ("checkpoint", "contribution", "update", "agent"))
                and body["checkpoint"] != self.seed["checkpoint_id"])

    def _local(self):
        try:
            if self.path.is_symlink() or not self.path.is_file() or self.path.stat().st_size > MAX_FRAME * MAX_RECOVERY:
                return []
            receipt = json.loads(self.path.read_bytes())
            if not isinstance(receipt, dict) or set(receipt) != {"body", "fallbacks", "signature"}:
                return []
            signature = receipt.pop("signature")
            if (isinstance(receipt["fallbacks"], list) and len(receipt["fallbacks"]) < MAX_RECOVERY
                    and en.signer(signature, DOMAIN + "/receipt", receipt) == self.own):
                return [body for body in [receipt["body"], *receipt["fallbacks"]]
                        if self._valid(body) and body["agent"] == self.own]
        except ERRORS:
            pass
        return []

    def _receive(self, profiles, connected, now):
        with self.lock:
            pending, self.pending = self.pending, {}
        for source, data in pending.items():
            try:
                raw = base64.b64decode(data, validate=True)
                if len(raw) > MAX_FRAME:
                    continue
                frame = json.loads(raw)
                if (not isinstance(frame, dict) or set(frame) != {"domain", "issued", "expires", "body", "signature"}
                        or frame["domain"] != DOMAIN or raw != canonical_json(frame)):
                    continue
                body, issued, expires = frame["body"], frame["issued"], frame["expires"]
                if (not self._valid(body) or type(issued) is not int or type(expires) is not int
                        or not 0 < expires - issued <= MAX_LEASE or issued > now + 30 or expires <= now):
                    continue
                agent = body["agent"]
                if (agent == self.own or agent not in connected
                        or profiles[agent]["holochain_agent_pubkey"] != source
                        or issued <= self.reports.get(agent, (0,))[0]):
                    continue
                signature = frame.pop("signature")
                if en.signer(signature, DOMAIN, frame) == agent:
                    self.reports[agent] = (issued, source, body, expires)
            except ERRORS:
                continue
        self.reports = {a: row for a, row in self.reports.items()
                        if a in connected and a in profiles and profiles[a]["holochain_agent_pubkey"] == row[1]
                        and row[0] <= now + 30 and now < min(row[3], profiles[a]["expires_at_unix_seconds"])}

    def poll(self, client, profiles, connected, records):
        """Profiles are the peer service's current verified Holochain bindings."""
        now = int(time.time())
        self._receive(profiles, connected, now)
        claims = {(a, row[2]["contribution"]): row[2] for a, row in self.reports.items()}
        local = self._local()
        claims.update({(self.own, body["contribution"]): body for body in local})
        highest, indexed = 0, set()
        for row in records:
            entry = row.get("contribution") if isinstance(row, dict) else None
            if not isinstance(entry, dict) or not _id(entry.get("agent_id")) or not _id(entry.get("contribution_id")):
                continue
            agent = entry["agent_id"]
            body, profile = claims.get((agent, entry["contribution_id"])), profiles.get(agent)
            if (not body or not profile or profile["expires_at_unix_seconds"] <= now
                    or profile["holochain_agent_pubkey"] != row.get("holochain_agent_pubkey")
                    or entry.get("parent_checkpoint_sha256") != address(self.seed)
                    or entry.get("tokenizer_id") != self.seed["tokenizer_id"]
                    or entry.get("architecture_id") != self.seed["architecture"]["architecture_version"]
                    or entry.get("checkpoint_sha256") != body["checkpoint"]
                    or entry.get("update_sha256") != body["update"]):
                continue
            if agent == self.own:
                indexed.add(body["contribution"])
            else:
                highest = max(highest, body["generation"])
        published = next((body for body in local if body["contribution"] in indexed), None)
        if published:
            highest = max(highest, published["generation"])
        if published and connected:
            # Give late joiners priority, while reserving part of the batch for
            # older connections even when new profiles keep arriving.
            newcomers = sorted(connected - self.previous)[:MAX_BATCH // 2]
            agents = sorted(connected - set(newcomers))
            self.cursor %= max(1, len(agents))
            targets = newcomers + (agents[self.cursor:] + agents[:self.cursor])[:MAX_BATCH - len(newcomers)]
            self.cursor += len(targets) - len(newcomers)
            # Cover two full rotations, including when the receiver refreshes
            # much faster. The lease is signed, capped and subject to live probes.
            rotations = (len(connected) + MAX_BATCH - 1) // MAX_BATCH
            lease = min(MAX_LEASE, max(120, 2 * rotations * self.interval + 30))
            frame = dict(domain=DOMAIN, issued=now, expires=now + lease, body=published)
            frame["signature"] = en.sign(self.key, DOMAIN, frame)
            try:
                client.call("evolution-generation-v1", contribution_id=TARGET,
                            peers=[profiles[a]["holochain_agent_pubkey"] for a in targets],
                            frame_json=canonical_json(frame).decode())
            except ERRORS:
                pass  # Retry next poll. No effect on ordinary model exchange.
        self.previous = set(connected)
        return highest
