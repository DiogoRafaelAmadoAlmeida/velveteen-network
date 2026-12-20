"""A desktop can initiate one model or lend capacity to a chosen Holochain identity."""
from __future__ import annotations

import json
from pathlib import Path
import secrets
from threading import Event, Lock, Thread
import time

import torch

from .generations import _id
from .checkpoint_sync import _durable_json
from .model_parallel import FAULT, Pipeline
from .parallel_layers import Stage, weight_bytes
from .parallel_learning import train
from .parallel_worker import MIB, checked_config, content, decode, encode
from .tokenizer import ByteBPETokenizer, EOS_ID


class Participants:
    """Only recently joined computers may be allocated work. Membership is renewable."""

    def __init__(self, wire):
        self.wire = wire
        self.agent_id = wire.agent_id
        self.members = {}
        self.lock = Lock()

    def join(self, peer):
        with self.lock:
            self.members[peer] = time.monotonic() + 75

    def leave(self, peer):
        with self.lock:
            self.members.pop(peer, None)

    def refresh(self):
        with self.lock:
            now = time.monotonic()
            self.members = {p: until for p, until in self.members.items() if until > now}
            return set(self.members)

    def call(self, agent, *args, **kwargs):
        with self.lock:
            if self.members.get(agent, 0) <= time.monotonic():
                raise ValueError("This participant must rejoin before receiving data.")
        return self.wire.call(agent, *args, **kwargs)


def _summary(model):
    return {k: model[k] for k in ("owner", "model_id", "generation", "layers", "weight_bytes",
                                  "capacity_bytes", "replica_bytes", "assigned_bytes", "placements",
                                  "growth_peak")}


class Pool:
    def __init__(self, root, identity, worker, seed, evaluation, *, copies=0):
        self.identity, self.seed, self.evaluation = identity, seed, evaluation
        self.pipe = Pipeline(Path(root) / "session", identity, worker, copies=copies, progressive=True)
        self.worker = worker
        self.settings = self.pipe.root / "resources.json"
        if self.settings.is_file():
            self._budget(json.loads(self.settings.read_bytes())["mib"])
        self.tokenizer = ByteBPETokenizer.load(seed / "tokenizer.json")
        self.wire = self.host = None
        self.operation = Lock()
        self.stop = Event()
        self.job = {"status": "idle"}
        self.cancel = Event()
        self.training_thread = None
        self.offers, self.model = [], None
        self.warning = self.network_error = ""
        self.peers = set()
        self.cursor = 0
        self.activity = ""
        if self.pipe.path.exists():
            self._resume()

    def _resume(self):
        self.model = _summary(self.pipe.restore())
        self.host = self.pipe.owner
        self.peers = None
        # A solo session has no leases to await. Verify its saved layers before
        # advertising readiness. The first discovery tick must not race chat.
        if set(self.model["assigned_bytes"]) == {self.host}:
            try:
                self._rebalance()
            except FAULT:
                # Keep the existing journal available for recovery or rollback.
                # _rebalance has set the user-visible warning and will retry.
                pass

    def connect(self, wire):
        if wire.agent_id != self.pipe.owner:
            raise ValueError("identity mismatch")
        self.wire = wire
        self.pipe.wire = Participants(wire)

    def _budget(self, mib):
        if type(mib) is not int or mib not in (64, 128, 256, 512, 1024, 2048, 4096):
            raise ValueError("Select a supported weight budget.")
        with self.worker.lock:
            self.worker.budget = mib * MIB
            self.worker.disk_budget = max(1024*MIB, self.worker.budget * 2)

    @property
    def role(self):
        return "host" if self.host == self.pipe.owner else "joined" if self.host else "available"

    def status(self):
        return dict(role=self.role, agent=self.pipe.owner, host=self.host, offers=self.offers,
                    model=self.model, activity=self.activity, warning=self.warning or self.network_error,
                    budget=self.worker.budget, resident=self.worker.current_bytes,
                    storage=self.worker.used, storage_limit=self.worker.disk_budget,
                    job=self.job, connected=self.wire is not None, saved=self.pipe.state is not None)

    def handle(self, agent, op, meta, data=b""):
        # Called only by the authenticated Holochain listener, never by the local web UI.
        if op == "offer":
            return {"hosting": self.role == "host", "tokenizer": self.tokenizer.tokenizer_id}, b""
        if self.role == "joined" and agent == self.host:
            return self.worker.handle(agent, op, meta, data)
        if self.role != "host":
            raise ValueError("join a session first")
        if op == "leave":
            self.pipe.wire.leave(agent)
            return {}, b""
        if op == "join":
            if meta.get("tokenizer") != self.pipe.tokenizer.tokenizer_id:
                raise ValueError("incompatible tokenizer")
            self.pipe.wire.join(agent)
            return {}, json.dumps(self.model, separators=(",", ":")).encode()
        # A joined participant may run the tied ends locally for its own chat.
        # Avoid blocking the wire's single incoming request thread during training.
        if (op not in {"head", "predict"} or agent not in self.pipe.wire.refresh()
                or not self.pipe.lock.acquire(blocking=False)):
            raise ValueError("inactive participant or model busy")
        try:
            state = self.pipe.state
            if (not any(agent in row for row in state["placements"])
                    or meta.get("model_id") != state["model_id"]):
                raise ValueError("wait for a current assignment")
            self.pipe.wire.join(agent)
            if op == "head":
                digest = state["digests"][0]
                return dict(config=state["config"], digest=digest), self.worker.read(self.host, digest)
            x = decode(data, self.pipe.config)
            if x.size(0) != 1:
                raise ValueError("one chat at a time")
            return {}, encode(self.pipe._blocks(state, x, None, {}, set()))
        finally:
            self.pipe.lock.release()

    def _join(self, host):
        _, data = self.wire.call(host, "join", {"tokenizer": self.tokenizer.tokenizer_id}, timeout=8)
        if len(data) > 4*MIB:
            raise ValueError("oversized session")
        model = _summary(json.loads(data))
        if (model["owner"] != host or not _id(model["model_id"])
                or not isinstance(model["placements"], list) or not 1 < len(model["placements"]) <= 4097
                or any(not isinstance(row, list) or not row or not all(_id(p) for p in row)
                       for row in model["placements"])
                or not isinstance(model["assigned_bytes"], dict)
                or any(not _id(k) or type(n) is not int or n < 0 for k, n in model["assigned_bytes"].items())
                or any(type(model[k]) is not int or model[k] < 0 for k in
                       ("layers", "generation", "growth_peak", "weight_bytes", "replica_bytes", "capacity_bytes"))):
            raise ValueError("invalid session description")
        return model

    def refresh(self, profiles):
        """Heartbeat independently of UI polls. Heavy placement only when membership changes."""
        if self.role == "available":
            # Expired computers can stay in the profile index for a day. Bound
            # each scan so unreachable devices do not freeze the session picker.
            ids = sorted(set(profiles) - {self.pipe.owner})
            cursor = self.cursor % max(1, len(ids))
            scan = (ids[cursor:] + ids[:cursor])[:8]
            self.cursor = (cursor + len(scan)) % max(1, len(ids))
            offers = [k for k in self.offers if k in profiles and k not in scan]
            for peer in scan:
                if self.stop.is_set() or self.host:
                    return
                if peer == self.pipe.owner:
                    continue
                try:
                    row, _ = self.wire.call(peer, "offer", {}, timeout=3)
                    if row.get("hosting") is True and row.get("tokenizer") == self.tokenizer.tokenizer_id:
                        offers.append(peer)
                        self.offers = sorted(offers)
                except FAULT:
                    continue
            self.offers = sorted(offers)
        elif self.role == "joined":
            host = self.host
            if self.operation.acquire(blocking=False):
                try:
                    if host and host == self.host:
                        self.model = self._join(host)
                        self.warning = ""
                finally:
                    self.operation.release()
        else:
            peers = self.pipe.wire.refresh()
            if (peers != self.peers or self.warning) and self.operation.acquire(blocking=False):
                try:
                    if self.job["status"] not in ("running", "stopping"):
                        self.activity = "Placing layers"
                        self._rebalance()
                finally:
                    self.activity = ""
                    self.operation.release()

    def _rebalance(self):
        try:
            self.model = _summary(self.pipe.rebalance())
        except FAULT:
            self.warning = "Cannot place every layer. Check memory and reconnect previous holders. The saved model is unchanged."
            raise
        self.peers = set(self.pipe.capacities) - {self.host}
        self.warning = ""

    @torch.no_grad()
    def _guest_chat(self, prompt, count):
        current = self._join(self.host)
        self.model = current
        if self.pipe.owner not in current["assigned_bytes"]:
            raise ValueError("Please wait for this computer to receive a layer.")
        revision = {"model_id": current["model_id"]}
        meta, raw = self.wire.call(self.host, "head", revision)
        cfg = checked_config(meta["config"])
        if (cfg.vocab_size != self.tokenizer.vocab_size or content(raw) != meta["digest"]
                or weight_bytes(cfg, 0) > self.worker.budget):
            raise ValueError("incompatible embedding")
        head = Stage(cfg, 0, raw)
        ids, result = self.tokenizer.encode(prompt, add_bos=True), []
        for _ in range(count):
            if self.stop.is_set():
                break
            seq = torch.tensor([ids[-cfg.context_length:]], dtype=torch.long)
            if seq.numel()*cfg.d_model > 2*MIB:
                raise ValueError("input exceeds activation limit")
            x = head.embed(seq)
            _, out = self.wire.call(self.host, "predict", revision, encode(x))
            logits = head.project(decode(out, cfg, x.shape)[:, -1:])
            if not torch.isfinite(logits).all():
                raise ValueError("invalid output logits")
            token = int(logits[0, -1].argmax())
            if token == EOS_ID:
                break
            ids.append(token)
            result.append(token)
        return self.tokenizer.decode(result)

    def _learn(self, job_id):
        def report(event):
            self.job = dict(self.job, progress=event)
            if event.get("status") == "completed":
                self.model = _summary(self.pipe.describe())

        try:
            train(self.pipe, self.identity, self.evaluation, discover_books=True, steps=0,
                  cancel=self.cancel, report=report)
            status = "completed"
        except InterruptedError:
            status = "cancelled"
        except Exception as exc:
            self.job = dict(self.job, error=str(exc))
            status = "failed"
        finally:
            self.model = _summary(self.pipe.describe())
        if self.job["id"] == job_id:
            self.job = dict(self.job, status=status)

    def post(self, path, body):
        if path == "/api/training/stop":
            if self.job.get("id") != body.get("job_id") or self.job["status"] not in ("running", "stopping"):
                raise ValueError("No matching training job.")
            self.cancel.set()
            return {"status": "stopping"}
        if not self.operation.acquire(blocking=False):
            raise ValueError("The distributed model is busy. Please try again.")
        try:
            return self._action(path, body)
        finally:
            self.activity = ""
            self.operation.release()

    def _action(self, path, body):
        if self.job["status"] in ("running", "stopping") and path != "/api/chat":
            raise ValueError("Stop training before changing the model.")
        if path == "/api/pool/leave" and body.get("confirm") is True and self.role != "available":
            self._disconnect()
            self.host = self.model = None
            if self.wire:
                self.pipe.wire = Participants(self.wire)
            self.peers, self.offers, self.warning = set(), [], ""
            self.job = {"status": "idle"}
            with self.worker.lock:
                self.worker.tapes.clear()
                self.worker.cache.clear()
                self.worker.current_bytes = 0
        elif path == "/api/pool/start" and self.role == "available":
            self.activity = "Splitting the starter checkpoint"
            if "memory_mib" in body:
                self._budget(body["memory_mib"])
                _durable_json(self.settings, {"mib": body["memory_mib"]})
            if self.pipe.state is not None:
                self._resume()
            else:
                self.model = _summary(self.pipe.import_run(self.seed))
                self.host = self.pipe.owner
                self.peers = set()
        elif path == "/api/pool/join" and self.role == "available":
            host = body.get("host")
            if not _id(host) or host not in self.offers or body.get("consent") is not True:
                raise ValueError("Confirm the session and shared computation first.")
            if "memory_mib" in body:
                self._budget(body["memory_mib"])
            self.activity = "Joining the session"
            self.model = self._join(host)
            self.host = host
        elif path == "/api/chat" and self.model is not None:
            prompt, count = body.get("prompt"), body.get("max_new_tokens", 16)
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
                raise ValueError("Enter a prompt of up to 2,000 characters.")
            if type(count) is not int or not 1 <= count <= 64:
                raise ValueError("Generate between 1 and 64 tokens.")
            self.activity = "Generating a reply"
            if self.role == "joined":
                return {"text": self._guest_chat(prompt, count)}
            if not self.pipe.lock.acquire(blocking=False):
                raise ValueError("An update is being evaluated. Try again after this step.")
            try:
                return {"text": self.pipe.generate(prompt, count, cancel=self.stop)}
            finally:
                self.pipe.lock.release()
        elif self.role == "host":
            if path == "/api/pool/refresh":
                self.activity = "Placing layers"
                self._rebalance()
            elif path == "/api/pool/grow" and body.get("confirm") is True:
                self.activity = "Adding one trainable layer"
                self.model = _summary(self.pipe.grow())
            elif path == "/api/pool/rollback" and body.get("confirm") is True:
                self.activity = "Restoring the previous revision"
                self.model = _summary(self.pipe.rollback())
            elif path == "/api/training":
                if (body.get("confirm_train") is not True or body.get("confirm_internet") is not True
                        or not self.worker.training or not self.evaluation):
                    raise ValueError("Training requires consent to book downloads and shared learning.")
                self.cancel = Event()
                self.job = dict(status="running", id=secrets.token_hex(12))
                self.training_thread = Thread(target=self._learn, args=(self.job["id"],), daemon=True)
                self.training_thread.start()
                return self.job
            else:
                raise ValueError("Confirm the requested action first.")
        else:
            raise ValueError("That action is unavailable in this session.")
        return self.status()

    def _disconnect(self):
        if self.role == "joined":
            try:
                self.wire.call(self.host, "leave", {}, timeout=3)
            except FAULT:
                pass  # The host expires the lease even if this signal cannot arrive.

    def close(self):
        self.stop.set()
        self.cancel.set()
        self._disconnect()
        if self.training_thread:
            self.training_thread.join(timeout=5)
