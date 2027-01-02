"""Automatic Holochain participation for the opt-in desktop decoder."""
from __future__ import annotations

import json
import math
from pathlib import Path
import secrets
from threading import Event, Lock, Thread
import time

from .checkpoint_sync import _durable_json
from .generations import _id
from .layer_delta import CODEC
from .learning_health import LearningHealth
from .model_parallel import FAULT, MissingWeights
from .network_retention import NetworkRetention
from .parallel_capacity import memory_choices, memory_max_mib, storage_choices, storage_max_gib
from .parallel_learning import train
from .parallel_worker import GIB, MIB, StorageFull, content
from .shared_history import MAX_PAGE_RECORDS, MAX_RECORD, rank, unpack_page
from .shared_model import SharedPipeline
from .weight_archive import WeightCleanup

LEASE_SECONDS = 75
PROBE_SECONDS = 12
TRANSFER_SECONDS = 90
CATCHUP_SECONDS = 12
REJOIN_SECONDS = 120
REJOIN_INTERVAL = 600
TURN_SECONDS = 120
CATCHUP_STATES = ("checking", "retry", "storage", "missing", "declined")


class Pool:
    def __init__(self, root, identity, worker, seed, evaluation, *, copies=0):
        self.identity, self.seed, self.evaluation = identity, seed, evaluation
        self.worker = worker
        self.root = Path(root) / "shared-v2"
        self.settings = self.root / "resources.json"
        self._storage_change = Event()
        self._restore_limits()
        self.pipe = SharedPipeline(self.root / "model", identity, worker, seed, evaluation, copies)
        self.pipe.health = LearningHealth(self.pipe)
        self.totals = self.pipe.health.totals
        self.retention = NetworkRetention()
        self.cleanup = WeightCleanup()
        self.wire = None
        self.stop, self.cancel = Event(), Event()
        self.job = {"status": "idle"}
        self._attempts = 0
        self._peer_blocks = 0
        self._verified_heads = {}
        self._lag_view = None
        self._lag_window = None
        self._rejoin = None
        self._ancestry = None
        self._checking = None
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
        if self.pending:
            self.pipe.retain_for_peer()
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
        # A legacy workspace can have a few KiB left but no room for even its
        # smallest assigned stage. Recompute this lower bound on each placement.
        self._smallest_assignment = min(
            (size for size, hosts in zip(description["weights"], description["placements"], strict=True)
             if self.pipe.owner in hosts), default=0)
        self.model = {k: description[k] for k in (
            "model_id", "revision", "generation", "layers", "weight_bytes", "capacity_bytes",
            "replica_bytes", "assigned_bytes", "placements", "growth_peak")}
        self.model["previous"] = self.pipe.state["previous"]
        self.model["replica_bytes"] = max(0, self.model["replica_bytes"])
        self.pipe.health.select(self.pipe)
        self.retention.observe(self.pipe.tip)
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

    def _restore_limits(self):
        if self.settings.is_symlink() or self.settings.exists() and not self.settings.is_file():
            raise ValueError("Unsafe resource settings file.")
        if not self.settings.exists():
            # Keep the worker's original startup allowances, including custom CLI sizes.
            return
        limits = json.loads(self.settings.read_bytes())
        if (not isinstance(limits, dict) or not limits or limits.keys() - {"mib", "disk_bytes"}
                or "mib" in limits and (type(limits["mib"]) is not int or limits["mib"] <= 0)):
            raise ValueError("Invalid resource settings.")
        memory = limits["mib"] * MIB if "mib" in limits else self.worker.budget
        # Only v0.1.6 and earlier stored RAM alone. Reconstruct the old allowance
        # once and save exact bytes with the next edit, even for small workspaces.
        disk = limits["disk_bytes"] if "disk_bytes" in limits else max(GIB, 2 * memory)
        if type(disk) is not int or disk <= 0:
            raise ValueError("Invalid shard storage limit.")
        self.worker.set_disk_budget(disk, restore=True)
        self.worker.budget = memory

    def _save_limits(self, memory, disk):
        # The worker lock serializes settings writes with shard accounting.
        # Persist before changing either live limit or evicting cached weights.
        limits = {"disk_bytes": disk}
        if memory % MIB == 0:
            limits["mib"] = memory // MIB
        if self.settings.is_symlink() or self.settings.with_suffix(".tmp").is_symlink():
            raise ValueError("Unsafe resource settings file.")
        try:
            _durable_json(self.settings, limits)
        except OSError:
            raise ValueError("Could not save resource settings. Check free disk space and permissions.") from None

    def _memory(self, mib):
        maximum = memory_max_mib()
        if not maximum:
            raise ValueError("Could not determine this computer’s RAM capacity.")
        if type(mib) is not int or not 0 < mib <= maximum:
            raise ValueError(f"Choose a whole number of MiB from 1 to {maximum} for cached weights.")
        with self.worker.lock:
            self._save_limits(mib * MIB, self.worker.disk_budget)
            self.worker.budget = mib * MIB
            while self.worker.current_bytes > self.worker.budget:
                self.worker.current_bytes -= self.worker.cache.popitem(last=False)[1][2]

    def _storage(self, gib):
        with self.worker.lock:
            # Available space can change between displaying and saving a choice.
            maximum = storage_max_gib(self.worker.root, self.worker.used)
            if not maximum:
                raise ValueError("Cannot confirm at least 1 GiB of disk capacity for weights.")
            if type(gib) is not int or not 0 < gib <= maximum:
                raise ValueError(f"Choose a whole number of GiB from 1 to {maximum} for disk storage.")
            disk = gib * GIB
            if disk < self.worker.used:
                raise ValueError("Choose a disk limit that fits the weights already stored on this computer.")
            if disk < self.worker.disk_budget and self.job["status"] in ("running", "stopping"):
                raise ValueError("Stop local training before reducing disk storage.")
            self._save_limits(self.worker.budget, disk)
            self.worker.set_disk_budget(disk)
        self._storage_change.set()

    def _storage_blocked(self):
        with self.worker.lock:
            return (self.worker.storage_blocked
                    or self.worker.disk_budget - self.worker.used < self._smallest_assignment)

    def _hello(self):
        row = dict(genesis=self.pipe.space, tip=self.pipe.tip, budget=self.worker.budget, layer_codec=CODEC,
                   group_checks=True,
                   training=self.worker.training, reader=self.job["status"] == "running")
        if self.worker.training:
            row["reader_totals"] = self.totals.export()
        if row["reader"]:
            row["attempts"] = self._attempts
            row["ancestor_wait"] = True
            row["async_catchup"] = True
        generation, tip = self._progress
        if generation > self.pipe.state["generation"]:
            row["history_tip"] = tip
            checking = self._checking
            if self.worker.training and checking and checking[0] == tip:
                # Advisory only. No subject scores, local errors or book positions.
                row["catchup_status"] = checking[1]
        if self.worker.training:
            self.retention.advertise(self.pipe, row)
        return row

    def members(self):
        with self.directory:
            return self._members_locked()

    def _members_locked(self):
        now = time.monotonic()
        return {k: row for k, (until, row) in self.online.items() if until > now}

    def _greeting(self, peer):
        row = self._hello()
        # Announce support on first contact. Send actual reports only after
        # compatibility and support have been established in this session.
        if "reader_totals" in row and not isinstance(peer.get("reader_totals"), list):
            row["reader_totals"] = []
        return row

    def _remember(self, agent, row):
        if (not _id(agent) or agent == self.pipe.owner or row.get("genesis") != self.pipe.space
                or not _id(row.get("tip")) or type(row.get("budget")) is not int
                or not 0 < row["budget"] <= 2**50 or type(row.get("training")) is not bool
                or row["training"] != self.worker.training or type(row.get("reader")) is not bool):
            raise ValueError("incompatible distributed model")
        with self.worker.lock:
            self.pipe.retain_for_peer()
            with self.directory:
                now = time.monotonic()
                old = self.online.get(agent)
                if not old or old[0] <= now or self._peer_view(old[1]) != self._peer_view(row):
                    self._lag_window = None
                previous = old[1] if old and old[0] > now else None
                self.online[agent] = (now + LEASE_SECONDS, self.retention.remember(row, previous))
        if self.worker.training:
            self.totals.merge(row.get("reader_totals"))

    def _touch(self, agent):
        # Successful authenticated work keeps an existing membership alive.
        # Only status can establish membership or change its advertised tip.
        with self.directory:
            now = time.monotonic()
            lease = self.online.get(agent)
            if lease and lease[0] > now:
                self.online[agent] = (now + LEASE_SECONDS, lease[1])

    def status(self):
        with self.directory:
            peers = self._members_locked()
            lag = self._lag_view
            background = bool(lag and self._view(peers) == lag[0] and not self.pending
                              and self.model["revision"] == self.pipe.tip and self.pipe.ready
                              and self._progress[0] == self.model["generation"])
        current = set(peers) | {self.pipe.owner}
        catching = {peer for peer, row in peers.items() if background and row["tip"] != self.pipe.tip}
        placed = set(self.model["assigned_bytes"]) == current and self.pipe.ready
        protected = self.pipe.ready and set(self.model["assigned_bytes"]) == current - catching
        ram = memory_max_mib()
        with self.worker.lock:
            blocked = self._storage_blocked()
            used, storage, memory = self.worker.used, self.worker.disk_budget, self.worker.budget
            disk = storage_max_gib(self.worker.root, used)
        model, health = self.model, self.pipe.health.snapshot
        verified = self._verified_heads
        # These are observed session counters, never a guess at a remote book
        # cursor. Do not expose keys, prompts, titles or offsets here.
        activity = []
        for agent, peer in sorted(peers.items()):
            same = peer["tip"] == model["revision"]
            n = peer.get("attempts")
            seen = peer.get("history_tip") == model["revision"]
            state = peer.get("catchup_status") if seen and not same else None
            info = self.retention.detail(agent, peer)
            activity.append(dict(selected=same, reader=peer["reader"], catching_up=agent in catching,
                                 anchor_reported=_id(peer.get("study_anchor")), **info,
                                 generation=model["generation"] if same else verified.get(peer["tip"]),
                                 seen=seen, catchup_status=state if state in CATCHUP_STATES else None,
                                 attempts=n if peer["reader"] and type(n) is int and 0 <= n < 2**53 else None))
        if health and health["revision"] == model["revision"]:
            reports = self.totals.report()
            reports["legacy"] = sum(not isinstance(p.get("reader_totals"), list) for p in peers.values())
            health = dict(health, network=reports)
        else:
            health = None
        return dict(agent=self.pipe.owner, model=model, activity=self.activity,
                    network_retention=self.retention.status,
                    learning_health=health,
                    reader_activity=dict(attempts=self._attempts, peer_blocks=self._peer_blocks, peers=activity),
                    network_generation=self._progress[0],
                    warning=self.warning or self.network_error, budget=memory,
                    resident=self.worker.current_bytes, storage=used,
                    storage_limit=storage, job=self.job,
                    memory_max_mib=ram, storage_max_gib=disk,
                    memory_choices_mib=memory_choices(ram),
                    storage_choices_gib=storage_choices(disk, storage // GIB),
                    storage_blocked=blocked, reclaimed_bytes=self.worker.reclaimed_bytes,
                    reclaimed_shards=self.worker.reclaimed_shards,
                    reclaimed_history_bytes=self.worker.reclaimed_history_bytes,
                    reclaimed_history_shards=self.worker.reclaimed_history_shards,
                    cleanup_bytes=self.cleanup.freed, cleanup_shards=self.cleanup.removed,
                    cleanup_deferred=self.cleanup.deferred, cleanup_running=self.cleanup.walk is not None,
                    connected=self.wire is not None and not self.stop.is_set(), peers=len(current),
                    readers=sum(p["reader"] for p in peers.values()) + int(self.job["status"] == "running"),
                    catching_up=len(catching),
                    backed_up=protected and len(current - catching) > 1 and self.pipe.backed_up,
                    synced=placed and not self.warning and self.model["revision"] == self.pipe.tip
                    and all(p["tip"] == self.pipe.tip for p in peers.values()))

    def handle(self, agent, op, meta, data=b""):
        # Never make a nested outbound call on the Holochain request thread.
        if self.stop.is_set() or not op.startswith("shared/") or meta.get("genesis") != self.pipe.space:
            raise ValueError("incompatible distributed model")
        method = op[7:]
        if method == "status":
            self._remember(agent, meta)
            return self._greeting(meta), b""
        if agent not in self.members():
            raise ValueError("refresh membership first")
        result = self._serve(agent, method, meta, data)
        if method == "backward":
            with self.directory:
                self._peer_blocks += 1
        self._touch(agent)
        return result

    def _serve(self, agent, method, meta, data):
        if method == "record":
            if _id(meta.get("until")):
                if meta.get("page") == "zlib-v1":
                    packed = self.pipe.journal.page(meta["tip"], meta["until"], packed=True)
                    if len(packed) <= MAX_RECORD:
                        return {"page": "zlib-v1"}, packed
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
                self._lag_window = None
                self.pending[agent] = tip
                _durable_json(self.root / "pending.json", self.pending)
            return {}, b""
        # A concurrent reader may have just selected an existing digest for
        # a promotion. Such a request can only exclude files from the walk.
        with self.worker.lock:
            if self.cleanup.walk and len(self.cleanup.touched) >= 4096:
                self.cleanup.busy = True
            elif self.cleanup.walk:
                for d in [meta.get("digest"), meta.get("delta_from"), meta.get("prefer_delta")]:
                    if _id(d):
                        self.cleanup.touched.add(d)
                if method == "checks" and isinstance(meta.get("rows"), list):
                    for row in meta["rows"][:16]:
                        if isinstance(row, list) and len(row) == 2 and _id(row[1]):
                            self.cleanup.touched.add(row[1])
            return self.pipe.serve(agent, method, meta, data)

    def call(self, agent, op, meta, payload=b"", *, timeout=None):
        if self.stop.is_set() or agent not in self.members():
            raise ValueError("participant no longer online")
        if timeout is None:
            timeout = TRANSFER_SECONDS if op in ("put", "backup", "read", "forward", "backward") else 20
        reply = self.wire.call(agent, "shared/" + op, dict(meta, genesis=self.pipe.space), payload, timeout=timeout)
        self._touch(agent)
        return reply

    def announce(self, tip, data):
        for agent in self.members():
            if agent not in self.pipe.capacities:
                # Behind peers pull the newest signed suffix on their own
                # heartbeat. Never wait here for their acknowledgements.
                continue
            try:
                self.call(agent, "announce", {"tip": tip}, data)
            except FAULT:
                pass  # Peers also fetch complete missing suffixes on their next heartbeat.

    def _probe(self, profiles, *, lesson=False):
        # A slow background status probe must not block a ready reader.
        if not self.probing.acquire(blocking=not lesson):
            return
        try:
            known = self.members()
            if lesson:
                # The heartbeat still polls every participant. The fast
                # group can exchange fresh turn counters independently.
                known = {agent: row for agent, row in known.items() if row["tip"] == self.pipe.tip}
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
                    timeout = PROBE_SECONDS if agent in known else 4
                    row, _ = self.wire.call(agent, "shared/status", self._greeting(known.get(agent, {})),
                                            timeout=timeout)
                    self._remember(agent, row)
                except FAULT as exc:
                    with self.directory:
                        if self.online.get(agent) is not prior:
                            continue  # An inbound status renewed this lease during the probe.
                        if isinstance(exc, TimeoutError) and prior and prior[0] > time.monotonic():
                            continue  # Keep the existing expiry. Retry on the next heartbeat.
                        # A stale discovery profile that never joined the
                        # current group cannot keep restarting its grace period.
                        if self.online.pop(agent, None) is not None:
                            self._lag_window = None
                    if isinstance(exc, TimeoutError):
                        self._probe_retry[agent] = time.monotonic() + 30
        finally:
            self.probing.release()

    def _history(self, tip, agents, *, timeout=40):
        """Batch long histories. Old peers ignore 'until' and return one record."""
        page = {}
        until = self.pipe.tip
        refreshed = {}
        def fetch(record):
            if record in page:
                return page.pop(record)
            for peer in agents:
                try:
                    # The heartbeat itself may be waiting here. Renew both
                    # leases before a long transfer outlives the last probe.
                    with self.directory:
                        lease = self.online.get(peer)
                    if self.stop.is_set() or not lease:
                        continue
                    now = time.monotonic()
                    if (lease[0] <= now + timeout + PROBE_SECONDS
                            or now - refreshed.setdefault(peer, now) >= 30):
                        row, _ = self.wire.call(peer, "shared/status", self._greeting(lease[1]),
                                                timeout=min(timeout, PROBE_SECONDS))
                        self._remember(peer, row)
                        refreshed[peer] = time.monotonic()
                    request = {"tip": record, "until": until}
                    if tip == lease[1]["tip"]:
                        request["page"] = "zlib-v1"
                    reply, raw = self.call(peer, "record", request, timeout=timeout)
                    if not raw or len(raw) > MAX_RECORD:
                        continue
                    if reply.get("page") == "zlib-v1" and "page" in request:
                        parts = unpack_page(raw)
                    else:
                        parts = raw.split(b"\n", MAX_PAGE_RECORDS)
                        if len(parts) > MAX_PAGE_RECORDS:
                            continue
                    if content(parts[0]) != record:
                        continue
                    # The journal requests each parent by hash, checks its
                    # signature and replays every transition before we count.
                    page.clear()
                    page.update((content(part), part) for part in parts[1:])
                    return parts[0]
                except FAULT:
                    continue
            raise ValueError("missing shared model history")
        body = self.pipe.journal.sync(tip, fetch, resumable=True)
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

    def _sync(self, *, before_lesson=False):
        """Compare *verified* revisions, independent of discovery order or who came online first."""
        pipe = self.pipe
        self._lag_view = None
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
        issue = "retry"
        for tip, preferred in sources.items():
            if tip != pipe.tip:
                try:
                    body = self._history(tip, dict.fromkeys(preferred + list(live)))
                    candidates.append((rank(tip, body), tip, body))
                except FAULT:
                    unresolved = True
        pipe.discover()
        for _, tip, body in sorted(candidates):
            newer = tip == self._progress[1] and body["generation"] > pipe.state["generation"]
            if newer:
                self._checking = tip, "checking"
            try:
                if pipe.adopt(tip, body):
                    self._checking = None
                    break
                if newer and pipe.study_guard and (pipe.tip, tip) in pipe.study_guard.declined:
                    self._checking = tip, "declined"
            except FAULT as error:
                unresolved = True
                if newer:
                    issue = "missing" if isinstance(error, MissingWeights) else "retry"
                    self._checking = tip, "storage" if self._storage_blocked() else issue
        # A proven lagging peer stays visible, but only holders of the
        # selected revision take new assignments. Forks remain blocking.
        current = self.members()
        waiting = any(row["tip"] != pipe.tip for row in current.values())
        self._verified_heads = {tip: body["generation"] for _, tip, body in candidates}
        self.warning = ""
        if unresolved:
            self.warning = "Could not verify every update yet. Retrying from the last verified model."
        elif waiting:
            self.warning = "Waiting for connected computers to verify the same model before sharing new lessons."
        declined = pipe.study_guard and any(
            (pipe.tip, tip) in pipe.study_guard.declined for _, tip, _ in candidates)
        if not unresolved and declined:
            self.warning = "Kept the local model because a peer update failed the learning checks."
        elif waiting and not unresolved and not tips:
            self._lag_view = self._ancestor_view(current)
            if self._lag_view:
                self.warning = ""
                if any(row["tip"] != pipe.tip and row.get("history_tip") == pipe.tip
                       and row.get("catchup_status") == "storage" for row in current.values()):
                    self.warning = "A computer needs more disk space to finish catching up."
        if not waiting or self._lag_view:
            if not before_lesson or not pipe.ready:
                pipe.rebalance()
        self._snapshot()
        # Neither an unverified hint nor an unrelated branch can steer study.
        eligible = not (unresolved or declined) and (not waiting or self._lag_view)
        self.retention.update(pipe, current, self._verified_heads, eligible=bool(eligible))
        if declined:
            for _, tip, body in sorted(candidates):
                if (pipe.tip, tip) in pipe.study_guard.declined:
                    self.retention.refusal(pipe, tip, body)
                    break
        if unresolved:
            # A prior candidate's refusal is still advertised by its own hash.
            # Do not present it as the reason for an incomplete verification.
            self.retention.status = dict(state="storage" if self._storage_blocked() else issue,
                                         peers=len(current), subjects=[], reason="candidate")
        if not self._lag_view:
            with self.directory:
                self._lag_window = None
        if tips and not unresolved:
            with self.directory:
                for agent, tip in tips.items():
                    if self.pending.get(agent) == tip:
                        self.pending.pop(agent)
                _durable_json(self.root / "pending.json", self.pending)
        with self.directory:
            return not waiting and not (live and (unresolved or self.pending)) and not declined

    def refresh(self, profiles):
        self._probe(profiles)
        if self.stop.is_set() or not self.operation.acquire(blocking=False):
            return
        selected = self.pipe.tip
        try:
            if self.pipe.lock.acquire(blocking=False):
                try:
                    self.activity = "Synchronizing the shared model"
                    self._sync()
                    self.cleanup.advance(self)
                except TimeoutError:
                    self.warning = "A Holochain transfer timed out. Retrying from the last verified model."
                except FAULT:
                    self.warning = "Waiting for a verified copy of each layer and enough space. Retrying automatically."
                finally:
                    self.activity = ""
                    self.pipe.lock.release()
        finally:
            self.operation.release()
        if self.pipe.tip != selected and self.pipe.ready:
            # Report a successful selection to its holders immediately,
            # outside both locks, instead of waiting a full heartbeat.
            self._probe([], lesson=True)
        self._relay_progress()
        self.retention.fetch(self)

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

    def _ancestor_view(self, members):
        """Only a proven prefix of the selected signed chain can catch up independently."""
        pipe = self.pipe
        if self._progress[0] != pipe.state["generation"]:
            return None
        lag = {row["tip"] for row in members.values()} - {pipe.tip}
        if not lag or not lag <= self._verified_heads.keys():
            return None
        # Hints can block continuation but cannot prove ancestry. Walk the
        # authenticated local chain and require every advertised head on it.
        lag.update(row["history_tip"] for row in members.values() if _id(row.get("history_tip")))
        lag.discard(pipe.tip)
        # The selected chain has already passed journal replay, including
        # deterministic growth. Cache only the exact ancestors proved for
        # this parent, never a remote generation number or a disk marker.
        needed = frozenset(lag)
        if self._ancestry:
            anchor, proven = self._ancestry
            if anchor in (pipe.tip, pipe.state["previous"]):
                lag.difference_update(proven)
                lag.discard(anchor)
        if lag:
            try:
                generations = [pipe.journal.read(t)["generation"] for t in lag]
                oldest = min(generations)
                body = pipe.state
                while lag and body["previous"] and body["generation"] >= oldest:
                    lag.discard(body["previous"])
                    if lag:
                        body = pipe.journal.read(body["previous"])
            except FAULT:
                return None
            if lag:
                return None
        self._ancestry = pipe.tip, needed
        # A nearby reader can still rejoin promptly, even if a different
        # computer is thousands of updates behind.
        nearest = max(self._verified_heads[row["tip"]] for row in members.values() if row["tip"] != pipe.tip)
        distance = pipe.state["generation"] - nearest
        return self._view(members), distance

    @staticmethod
    def _peer_view(row):
        return (row["tip"], row.get("history_tip"), row["reader"],
                row.get("async_catchup") is True, row["budget"])

    def _view(self, members):
        return self.pipe.tip, tuple(sorted((k, self._peer_view(row)) for k, row in members.items()))

    def _reader_turn(self, *, continuing=False, members=None):
        # A courtesy turn, never a signing permission. Each completed attempt
        # (including a rejection) advances the rotation on a common view.
        readers = {self.pipe.owner: self._attempts}
        for agent, row in (self.members() if members is None else members).items():
            if continuing and (row["tip"] != self.pipe.tip or row.get("async_catchup") is not True):
                continue
            attempts = row.get("attempts")
            if row["reader"] and type(attempts) is int and 0 <= attempts < 2**63:
                readers[agent] = attempts
        return sorted(readers)[sum(readers.values()) % len(readers)] == self.pipe.owner

    def _rejoin_wait(self, members, now):
        """Give a protected revision time to transfer, with a pool-wide cooldown."""
        status = self.retention.status
        if not status or status["state"] != "protected":
            return 0
        tip = self.pipe.tip
        ready = any(row["tip"] != tip and self.retention.detail(agent, row).get("retention")
                    in ("measured", "estimated") and (row.get("history_tip") != tip
                    or row.get("catchup_status") not in ("declined", "retry", "storage", "missing"))
                    for agent, row in members.items())
        if not ready:
            return 0
        if (not self._rejoin or now >= self._rejoin[2]) and self._lag_view[1] > 1:
            self._rejoin = tip, now + REJOIN_SECONDS, now + REJOIN_INTERVAL
        if self._rejoin and self._rejoin[0] == tip:
            return max(0, self._rejoin[1] - now)
        return 0

    def _catchup(self):
        """Charge the grace period once per stable branch and participant view."""
        with self.directory:
            members = self._members_locked()
            view, distance = self._lag_view
            if (not self.pipe.ready or self.pending or self._progress[0] != self.pipe.state["generation"]
                    or self._view(members) != view):
                self._lag_window = None
                return {"status": "synchronizing"}
            # A rejected attempt changes no weights. It still rotates the
            # turn, but need not pay the same catch-up delay all over again.
            now = time.monotonic()
            if self._lag_window is None or self._lag_window[0] != view:
                # Give a just-published parent one short chance to rejoin.
                alone = all(row["tip"] != self.pipe.tip for row in members.values())
                grace = CATCHUP_SECONDS if alone and distance == 1 else 0
                self._lag_window = view, now + grace
            remaining = math.ceil(max(self._lag_window[1] - now, self._rejoin_wait(members, now)))
            if remaining > 0:
                return dict(status="catchup", behind=distance, remaining=remaining)
            if not self._reader_turn(continuing=True, members=members):
                return {"status": "turn"}
            return None

    def _before_lesson(self, event):
        """Wait outside the model lock and before opening a reading transaction."""
        waiting_since = view = None
        if self.members():
            # Advertise consent even if both readers started between heartbeats.
            self._probe([], lesson=True)
        while not self.cancel.is_set():
            with self.pipe.lock:
                aligned = self._sync(before_lesson=True)
                current = self.pipe.tip if aligned else self._lag_view
                if current != view:
                    view = current
                    waiting_since = time.monotonic()
                progress = {"status": "synchronizing"}
                if aligned:
                    progress = {"status": "turn"}
                    if self._reader_turn() or time.monotonic() - waiting_since >= TURN_SECONDS:
                        progress = None
                elif self._lag_view:
                    progress = self._catchup()
                    if (progress and progress["status"] == "turn"
                            and time.monotonic() - waiting_since >= TURN_SECONDS):
                        progress = None
                if progress is None:
                    self.job = dict(self.job, progress=event)
                    return
            self.job = dict(self.job, progress=progress)
            self.cancel.wait(3)
        raise InterruptedError("training stopped")

    def _learn(self, job_id):
        def wait_for_storage():
            if not self._storage_blocked():
                return
            self.job = dict(self.job, progress={"status": "storage"})
            while not self.cancel.is_set() and self._storage_blocked():
                # Raising the local limit or pressing Stop wakes immediately.
                # A peer's temporary reservations can also expire independently.
                self._storage_change.wait(2)
                self._storage_change.clear()
            if self.cancel.is_set():
                raise InterruptedError("training stopped")
            self.job = dict(self.job, progress={})

        def report(event):
            # A poll often misses the brief completion event. Keep the last
            # decision and book cursor through scoring, discovery and waits.
            changes = {"progress": event}
            status = event.get("status")
            if status == "training":
                changes["practice"] = event.get("practice")
            if event.get("practice"):
                changes["practice"] = event["practice"]
            elif event.get("study"):
                changes["study"] = event["study"]
            elif status == "training":
                changes["study"] = None
                key = event.get("book_id")
                changes["reader"] = {"key": key, "title": event["title"]} if key else None
                changes["reading"] = event.get("reading")
                if key and changes["reading"] and key == (self.job.get("reader") or {}).get("key"):
                    last = (self.job.get("reading") or {}).get("last_accepted")
                    changes["reading"] = dict(changes["reading"], last_accepted=last)
            elif status == "completed" and event.get("reading"):
                changes["reading"] = dict(event["reading"], last_accepted=event["accepted"])
            self.job = dict(self.job, **changes)
            if status == "completed":
                self._attempts += 1
                with self.pipe.lock:
                    self._snapshot()
                    # Long lessons can hold the pipeline through many heartbeats.
                    # The reading transaction and training decision are complete.
                    self.cleanup.advance(self, after_lesson=True)
                wait_for_storage()
            if status == "training":
                self._before_lesson(event)
                wait_for_storage()

        status = "cancelled"
        self._lag_window = None
        while not self.cancel.is_set():
            try:
                wait_for_storage()
                train(self.pipe, self.identity, self.evaluation, discover_books=True, steps=0,
                      mixed_curriculum=self.job.get("mixed_curriculum", False),
                      cancel=self.cancel, report=report)
                status = "completed"
                break
            except InterruptedError:
                break
            except FAULT:
                self._lag_window = None
                if self._storage_blocked():
                    continue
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
            self._storage_change.set()
            return {"status": "stopping"}
        if path == "/api/pool/storage":
            # An increase must remain possible while the model is busy. The
            # worker lock protects the reservation check and both settings.
            self._storage(body.get("storage_gib"))
            return self.status()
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
                try:
                    self._latest()
                except (StorageFull, RuntimeError):
                    # Holochain peers return a generic rejection when a write
                    # fails. Only try the selected revision, and still require
                    # a usable, verified copy of every layer during inference.
                    self.warning = "Could not finish synchronization. Using the last verified model."
                    self._snapshot()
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
                self._memory(body.get("memory_mib"))
                try:
                    self._latest()
                except FAULT:
                    # The setting is already durable. A smaller cache can leave
                    # the current peers unable to place all layers immediately.
                    self.warning = "RAM limit saved. Waiting to synchronize the shared model."
                    self._snapshot()
        elif path == "/api/training":
            mixed = body.get("mixed_curriculum", False)
            if type(mixed) is not bool:
                raise ValueError("Confirm the mixed curriculum with a boolean choice.")
            if (body.get("confirm_train") is not True or body.get("confirm_internet") is not True
                    or not self.worker.training):
                raise ValueError("Training requires consent to book downloads and shared learning.")
            with self.worker.lock:
                self.cancel = Event()
                self.job = dict(status="running", id=secrets.token_hex(12), mixed_curriculum=mixed)
            self.training_thread = Thread(target=self._learn, args=(self.job["id"],), daemon=True)
            self.training_thread.start()
            return self.job
        else:
            raise ValueError("Unknown desktop action.")
        return self.status()

    def close(self):
        self.stop.set()
        self.cancel.set()
        self._storage_change.set()
        if self.training_thread:
            self.training_thread.join(timeout=5)
