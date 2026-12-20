"""Automatic Holochain participation for the opt-in desktop decoder."""
from __future__ import annotations

import json
from pathlib import Path
import secrets
from threading import Event, Lock, Thread
import time

from .checkpoint_sync import _durable_json
from .generations import _id
from .model_parallel import FAULT
from .parallel_learning import train
from .parallel_worker import MIB, content
from .shared_history import MAX_PAGE_RECORDS, MAX_RECORD, rank
from .shared_model import SharedPipeline


class Pool:
    def __init__(self, root, identity, worker, seed, evaluation, *, copies=0):
        self.identity, self.seed, self.evaluation = identity, seed, evaluation
        self.worker = worker
        self.root = Path(root) / "shared-v2"
        self.settings = self.root / "resources.json"
        if self.settings.is_file():
            self._budget(json.loads(self.settings.read_bytes())["mib"])
        self.pipe = SharedPipeline(self.root / "model", identity, worker, seed, evaluation, copies)
        self.wire = None
        self.stop, self.cancel = Event(), Event()
        self.job = {"status": "idle"}
        self.training_thread = None
        self.warning = self.network_error = self.activity = ""
        self.operation, self.directory, self.probing = Lock(), Lock(), Lock()
        self.online = {}
        self._probe_retry = {}
        self._relay_retry = {}
        pending = self.root / "pending.json"
        self.pending = json.loads(pending.read_bytes()) if pending.exists() else {}
        if not isinstance(self.pending, dict) or not all(_id(a) and _id(t) for a, t in self.pending.items()):
            raise ValueError("invalid pending history")
        # A complete signed history can arrive before its weights. Retain the
        # latest observed depth separately from the model ready for chat.
        self._progress_path = self.root / "network-tip.json"
        self._progress = (0, self.pipe.space)
        try:
            if not self._progress_path.is_symlink() and self._progress_path.stat().st_size <= 128:
                tip = json.loads(self._progress_path.read_bytes())
                body = self.pipe.state if tip == self.pipe.tip else self.pipe.journal.verify(tip)
                self._observe(tip, body, save=False)
        except FAULT:
            # An optional index cannot prevent startup or authorize a model.
            pass
        self.cursor = 0
        self._snapshot()
        if not self.pipe.ready:
            self.warning = "Waiting for enough memory and a verified copy of every layer."

    def _snapshot(self):
        description = self.pipe.describe()
        self.model = {k: description[k] for k in (
            "model_id", "revision", "generation", "layers", "weight_bytes", "capacity_bytes",
            "replica_bytes", "assigned_bytes", "placements", "growth_peak")}
        self.model["previous"] = self.pipe.state["previous"]
        self.model["replica_bytes"] = max(0, self.model["replica_bytes"])
        self._observe(self.pipe.tip, self.pipe.state)

    def _observe(self, tip, body, *, save=True):
        """Only accept results of local selection or a complete journal replay."""
        with self.directory:
            if body["generation"] <= self._progress[0]:
                return
            self._progress = (body["generation"], tip)
            if save:
                try:
                    # Persist a content address, never an unchecked counter.
                    _durable_json(self._progress_path, tip)
                except OSError:
                    pass  # The journal and local selection remain authoritative.

    def connect(self, wire):
        if wire.agent_id != self.pipe.owner:
            raise ValueError("identity mismatch")
        self.wire = wire
        self.pipe.wire = self

    def _budget(self, mib):
        if type(mib) is not int or mib not in (64, 128, 256, 512, 1024, 2048, 4096):
            raise ValueError("Select a supported weight budget.")
        with self.worker.lock:
            self.worker.budget = mib * MIB
            self.worker.disk_budget = max(1024*MIB, self.worker.budget * 2)
            while self.worker.current_bytes > self.worker.budget:
                self.worker.current_bytes -= self.worker.cache.popitem(last=False)[1][2]

    def _hello(self):
        row = dict(genesis=self.pipe.space, tip=self.pipe.tip, budget=self.worker.budget,
                   training=self.worker.training, reader=self.job["status"] == "running")
        generation, tip = self._progress
        if generation > self.pipe.state["generation"]:
            row["history_tip"] = tip
        return row

    def members(self):
        with self.directory:
            now = time.monotonic()
            return {k: row for k, (until, row) in self.online.items() if until > now}

    def _remember(self, agent, row):
        if (not _id(agent) or agent == self.pipe.owner or row.get("genesis") != self.pipe.space
                or not _id(row.get("tip")) or type(row.get("budget")) is not int
                or not 0 < row["budget"] <= 2**50 or type(row.get("training")) is not bool
                or row["training"] != self.worker.training or type(row.get("reader")) is not bool):
            raise ValueError("incompatible distributed model")
        with self.directory:
            self.online[agent] = (time.monotonic() + 35, row)

    def status(self):
        peers = self.members()
        current = set(peers) | {self.pipe.owner}
        placed = set(self.model["assigned_bytes"]) == current and self.pipe.ready
        return dict(agent=self.pipe.owner, model=self.model, activity=self.activity,
                    network_generation=self._progress[0],
                    warning=self.warning or self.network_error, budget=self.worker.budget,
                    resident=self.worker.current_bytes, storage=self.worker.used,
                    storage_limit=self.worker.disk_budget, job=self.job,
                    connected=self.wire is not None and not self.stop.is_set(), peers=len(current),
                    readers=sum(p["reader"] for p in peers.values()) + int(self.job["status"] == "running"),
                    backed_up=placed and len(current) > 1 and self.pipe.backed_up,
                    synced=placed and not self.warning and self.model["revision"] == self.pipe.tip
                    and all(p["tip"] == self.pipe.tip for p in peers.values()))

    def handle(self, agent, op, meta, data=b""):
        # Never make a nested outbound call on the Holochain request thread.
        if self.stop.is_set() or not op.startswith("shared/") or meta.get("genesis") != self.pipe.space:
            raise ValueError("incompatible distributed model")
        method = op[7:]
        if method == "status":
            self._remember(agent, meta)
            return self._hello(), b""
        if agent not in self.members():
            raise ValueError("refresh membership first")
        if method == "record":
            if _id(meta.get("until")):
                return {}, self.pipe.journal.page(meta["tip"], meta["until"])
            return {}, self.pipe.journal.raw(meta["tip"])
        if method == "announce":
            # Make the newly signed suffix durable even if its author disappears
            # before our next poll. Selection still requires local evaluation.
            tip = meta["tip"]
            def received(record):
                if record != tip:
                    raise ValueError("missing earlier history")
                return data
            body = self.pipe.journal.sync(tip, received)
            self._observe(tip, body)
            with self.directory:
                self.pending[agent] = tip
                _durable_json(self.root / "pending.json", self.pending)
            return {}, b""
        return self.pipe.serve(agent, method, meta, data)

    def call(self, agent, op, meta, payload=b"", *, timeout=20):
        if self.stop.is_set() or agent not in self.members():
            raise ValueError("participant no longer online")
        return self.wire.call(agent, "shared/" + op, dict(meta, genesis=self.pipe.space), payload, timeout=timeout)

    def announce(self, tip, data):
        for agent in self.members():
            try:
                self.call(agent, "announce", {"tip": tip}, data)
            except FAULT:
                pass  # Peers also fetch complete missing suffixes on their next heartbeat.

    def _probe(self, profiles):
        with self.probing:
            known = self.members()
            # A signed Holochain profile can outlive its computer. Repeated
            # timeouts share the same sender as replies to newly arrived peers.
            # Keep looking for others, and accept incoming status immediately.
            now = time.monotonic()
            candidates = {p for p in profiles if _id(p) and p != self.pipe.owner and p not in known}
            self._probe_retry = {p: due for p, due in self._probe_retry.items()
                                 if p in candidates and due > now}
            new = sorted(candidates - self._probe_retry.keys())
            if new:
                self.cursor %= len(new)
                new = (new[self.cursor:] + new[:self.cursor])[:4]
                self.cursor += len(new)
            for agent in [*known, *new]:
                if self.stop.is_set():
                    return
                with self.directory:
                    prior = self.online.get(agent)
                try:
                    row, _ = self.wire.call(agent, "shared/status", self._hello(), timeout=4)
                    self._remember(agent, row)
                except FAULT as exc:
                    with self.directory:
                        if self.online.get(agent) is not prior:
                            continue  # An inbound status renewed this lease during the probe.
                        self.online.pop(agent, None)
                    if isinstance(exc, TimeoutError):
                        self._probe_retry[agent] = time.monotonic() + 30

    def _history(self, tip, agents, *, timeout=20):
        """Batch long histories. Old peers ignore 'until' and return one record."""
        page = {}
        until = self.pipe.tip
        def fetch(record):
            if record in page:
                return page.pop(record)
            for peer in agents:
                try:
                    _, raw = self.call(peer, "record", {"tip": record, "until": until}, timeout=timeout)
                    if not raw or len(raw) > MAX_RECORD:
                        continue
                    parts = raw.split(b"\n", MAX_PAGE_RECORDS)
                    if len(parts) > MAX_PAGE_RECORDS or content(parts[0]) != record:
                        continue
                    # The journal requests each parent by hash, checks its
                    # signature and replays every transition before we count.
                    page.clear()
                    page.update((content(part), part) for part in parts[1:])
                    return parts[0]
                except FAULT:
                    continue
            raise ValueError("missing shared model history")
        body = self.pipe.journal.sync(tip, fetch)
        self._observe(tip, body)
        return body

    def _relay_progress(self):
        """Check optional histories on the heartbeat, outside both model locks."""
        offers = {}
        for agent, row in self.members().items():
            tip = row.get("history_tip")
            if _id(tip) and tip not in (row["tip"], self._progress[1]):
                offers.setdefault(tip, []).append(agent)
        self._relay_retry = {t: due for t, due in self._relay_retry.items() if t in offers}
        # Try one advertised history per tick. Unavailable relays cannot
        # trigger requests to unrelated participants or delay chat selection.
        if offers:
            tip = min(offers, key=lambda t: self._relay_retry.get(t, 0))
            if self._relay_retry.get(tip, 0) <= time.monotonic():
                try:
                    self._history(tip, offers[tip], timeout=4)
                    self._relay_retry[tip] = float("inf")
                except FAULT:
                    self._relay_retry[tip] = time.monotonic() + 30

    def _sync(self):
        """Compare *verified* revisions, independent of discovery order or who came online first."""
        pipe = self.pipe
        with self.directory:
            tips = dict(self.pending)
        live = self.members()
        sources = {}
        for agent, row in live.items():
            sources.setdefault(row["tip"], []).append(agent)
        for tip in tips.values():
            sources.setdefault(tip, [])
        candidates = []
        unresolved = False
        for tip, preferred in sources.items():
            if tip != pipe.tip:
                try:
                    body = self._history(tip, dict.fromkeys(preferred + list(live)))
                    candidates.append((rank(tip, body), tip, body))
                except FAULT:
                    unresolved = True
        pipe.discover()
        for _, tip, body in sorted(candidates):
            try:
                if pipe.adopt(tip, body):
                    break
            except FAULT:
                unresolved = True
        pipe.rebalance()
        self._snapshot()
        self.warning = ("Some advertised updates could not be verified. Using the last verified model."
                        if unresolved else "")
        if tips and not unresolved:
            with self.directory:
                for agent, tip in tips.items():
                    if self.pending.get(agent) == tip:
                        self.pending.pop(agent)
                _durable_json(self.root / "pending.json", self.pending)

    def refresh(self, profiles):
        self._probe(profiles)
        if self.stop.is_set() or not self.operation.acquire(blocking=False):
            return
        try:
            if self.pipe.lock.acquire(blocking=False):
                try:
                    self.activity = "Synchronizing the shared model"
                    self._sync()
                except FAULT:
                    self.warning = "Waiting for enough memory and a verified copy of every layer. Retrying automatically."
                finally:
                    self.activity = ""
                    self.pipe.lock.release()
        finally:
            self.operation.release()
        self._relay_progress()

    def _latest(self):
        if self.wire:
            try:
                self._probe(self.wire.refresh())
                self.network_error = ""
            except FAULT:
                self.network_error = "Could not refresh Holochain participants."
                self._probe([])
        self._sync()

    def train_once(self, dataset, *, lr=.01, start=0):
        """One local public lesson, including the same sync and scoring as continuous learning."""
        with self.operation, self.pipe.lock:
            self._latest()
            result = train(self.pipe, self.identity, self.evaluation, dataset=dataset, steps=1,
                           cancel=self.cancel, report=lambda _: None, lr=lr, start_offset=start)
            self._snapshot()
            return result

    def _learn(self, job_id):
        def report(event):
            self.job = dict(self.job, progress=event)
            if event.get("status") == "training" and event.get("book_id"):
                self.job = dict(self.job, reader={"key": event["book_id"], "title": event["title"]})
            if event.get("status") == "completed":
                with self.pipe.lock:
                    self._snapshot()
            if event.get("status") == "training":
                with self.pipe.lock:
                    self._sync()

        status = "cancelled"
        while not self.cancel.is_set():
            try:
                train(self.pipe, self.identity, self.evaluation, discover_books=True, steps=0,
                      cancel=self.cancel, report=report)
                status = "completed"
                break
            except InterruptedError:
                break
            except FAULT:
                self.warning = "Learning paused. Retrying with the available computers and saved layers."
                self.cancel.wait(5)
            except Exception:
                status = "failed"
                break
        if self.job["id"] == job_id:
            self.job = dict(self.job, status=status)

    def post(self, path, body):
        if path == "/api/training/stop":
            if self.job.get("id") != body.get("job_id") or self.job["status"] not in ("running", "stopping"):
                raise ValueError("No matching training job.")
            self.job = dict(self.job, status="stopping")
            self.cancel.set()
            return {"status": "stopping"}
        if not self.operation.acquire(blocking=path == "/api/chat"):
            raise ValueError("The distributed model is synchronizing. Please try again.")
        try:
            return self._action(path, body)
        finally:
            self.activity = ""
            self.operation.release()

    def _action(self, path, body):
        if path == "/api/chat":
            prompt, count = body.get("prompt"), body.get("max_new_tokens", 16)
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
                raise ValueError("Enter a prompt of up to 2,000 characters.")
            if type(count) is not int or not 1 <= count <= 64:
                raise ValueError("Generate between 1 and 64 tokens.")
            self.activity = "Checking the latest shared model"
            with self.pipe.lock:
                self._latest()
                self.activity = "Generating a reply"
                text = self.pipe.generate(prompt, count, cancel=self.stop)
                return dict(text=text, revision=self.pipe.tip, generation=self.model["generation"],
                            network_generation=self._progress[0], peers=len(self.model["assigned_bytes"]))
        if path == "/api/pool/refresh":
            with self.pipe.lock:
                self._latest()
        elif self.job["status"] in ("running", "stopping"):
            raise ValueError("Stop local training before changing this setting.")
        elif path == "/api/pool/memory":
            with self.pipe.lock:
                self._budget(body.get("memory_mib"))
                _durable_json(self.settings, {"mib": body["memory_mib"]})
                self._latest()
        elif path == "/api/training":
            if (body.get("confirm_train") is not True or body.get("confirm_internet") is not True
                    or not self.worker.training):
                raise ValueError("Training requires consent to book downloads and shared learning.")
            self.cancel = Event()
            self.job = dict(status="running", id=secrets.token_hex(12))
            self.training_thread = Thread(target=self._learn, args=(self.job["id"],), daemon=True)
            self.training_thread.start()
            return self.job
        else:
            raise ValueError("Unknown desktop action.")
        return self.status()

    def close(self):
        self.stop.set()
        self.cancel.set()
        if self.training_thread:
            self.training_thread.join(timeout=5)
