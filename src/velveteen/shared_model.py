"""Owner-independent desktop decoder. Signed learning history is separate from live placement."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
from threading import Event

import torch
from torch.nn import functional as F

from . import enrollment as en
from . import layer_delta
from .checkpoint_sync import _durable_json, _sync_directory
from .generations import _id
from .model_parallel import FAULT, Pipeline, placement
from .network_retention import StudyRecords
from .parallel_layers import CheckpointSource, Stage, shared_identity_block, stages, weight_bytes
from .parallel_learning import _holdout, _prepared, _tokens
from .parallel_worker import MIB, backward_block, checked_config, content
from .shared_history import Journal, rank, LOSS_TOLERANCE
from .study_guard import StudyGuard
from .tokenizer import ByteBPETokenizer

POINTER = "velveteen-shared-decoder-local-selection-v1"
RETENTION = "velveteen-shared-decoder-solo-files-v1"
CHECK_GROUP = 16
CHECK_BYTES = 16 * MIB


class SharedPipeline(Pipeline):
    """Reuse the decoder math, but bind storage to the common seed and tapes to the caller."""

    _new_block = staticmethod(shared_identity_block)

    def __init__(self, root, identity, worker, seed, evaluation, copies=0):
        super().__init__(root, identity, worker, copies=copies, progressive=True)
        self._receipt = self.root / "local-retention.json"
        self._publication = None
        self.superseded = deque(maxlen=128)
        self.seed_run = Path(seed)
        self._transfers = None
        self.tokenizer = ByteBPETokenizer.load(Path(seed) / "tokenizer.json")
        material = _prepared(evaluation)
        self.validation = _tokens(self.tokenizer, material.validation_documents, Event())
        with CheckpointSource(seed) as source:
            cfg = self.base = checked_config(source.config.to_dict())
            if self.tokenizer.tokenizer_id != source.tokenizer_id or self.tokenizer.vocab_size != cfg.vocab_size:
                raise ValueError("invalid shared decoder tokenizer")
            digests = [content(source.extract(i)) for i in stages(cfg)]
            self._seed_digests = frozenset(digests)
            self.journal = Journal(self.root, cfg, source.tokenizer_id, digests, material.manifest["dataset_id"])
            self.space = self.journal.genesis
            self.study_records = StudyRecords(self)
        saved = self.root / "tokenizer.json"
        if saved.is_symlink() or self.path.is_symlink():
            raise ValueError("unsafe shared decoder directory")
        if not saved.exists():
            self.tokenizer.save(saved)
        if ByteBPETokenizer.load(saved).tokenizer_id != self.tokenizer.tokenizer_id:
            raise ValueError("shared tokenizer mismatch")
        self.tip = self.space
        self.backed_up = False
        self.ready = False
        if self.path.exists():
            selected = json.loads(self.path.read_bytes())
            pointer = selected["body"]
            if en.signer(selected["signature"], POINTER, pointer) != self.owner:
                raise ValueError("invalid local model selection")
            self.tip = pointer["tip"]
        body = self.journal.verify(self.tip)
        # A trained workspace needs no second copy of the bundled checkpoint.
        missing = [(i, d) for i, d in enumerate(digests)
                   if d in body["digests"] and not worker.present(self.space, d)]
        if missing:
            with worker.lock, CheckpointSource(self.seed_run) as source:
                for i, digest in missing:
                    raw = source.extract(i)
                    if content(raw) != digest:
                        raise ValueError("packaged seed changed during startup")
                    worker._store(self.space, raw)
        # A previously selected, locally signed tip already passed our exam.
        # Its old holders need not reappear to verify a newer candidate.
        self._score = body["loss"]
        self._seed_score = None
        self.config = checked_config(body["config"])
        self.state = dict(body, placements=[[] for _ in body["digests"]])
        self.study_guard = StudyGuard.open(self, self.journal.evaluation)
        try:
            self.rebalance()
        except FAULT:
            if self.tip == self.space:
                raise
            # A larger model may need returning holders. Never replace it with a new seed.
            self.ready = False

    def _event(self, tip):
        return self.journal.read(tip)

    def _base_bytes(self, digest, limit):
        # Only immutable, hash-checked files in this model's namespace. A
        # caller's temporary training attempt can never be used as a base.
        try:
            path = self.worker._path(self.space, digest)
            maximum = path.stat().st_size if path.exists() else layer_delta.MAX_BASE
            if maximum <= limit:
                return self.worker.read(self.space, digest)
        except (OSError, ValueError):
            pass
        return None

    def serve(self, agent, op, meta, payload, *, reading_length=None):
        if reading_length is not None and (agent != self.owner or op not in ("forward", "backward")):
            raise ValueError("extended reading requires local training")
        if op not in {"capacity", "forget", "put", "check", "checks", "read", "stored", "backup", "forward", "backward",
                      "promote"}:
            raise ValueError("unknown shared operation")
        if agent != self.owner:
            self.retain_for_peer()
        if op not in {"capacity", "forget"}:
            cfg = checked_config(meta["config"])
            if cfg.n_layers < self.base.n_layers or replace(cfg, n_layers=self.base.n_layers) != self.base:
                raise ValueError("incompatible decoder")
        if op == "checks":
            # Only durable stages. No trial, step or caller-selected operation
            # is passed through to the worker. Validate the entire bound first.
            rows = meta.get("rows")
            if (payload or meta.keys() - {"config", "rows", "genesis"}
                    or not isinstance(rows, list) or not 1 <= len(rows) <= CHECK_GROUP
                    or any(not isinstance(r, list) or len(r) != 2 or type(r[0]) is not int
                           or not 0 <= r[0] <= cfg.n_layers or not _id(r[1]) for r in rows)
                    or len({i for i, _ in rows}) != len(rows)
                    or sum(weight_bytes(cfg, i) for i, _ in rows) > CHECK_BYTES):
                raise ValueError("invalid stage check group")
            for i, digest in rows:
                query = dict(config=meta["config"], index=i, digest=digest)
                ack, _ = self.worker.handle(self.space, "check", query)
                if ack.get("digest") != digest:
                    raise ValueError("invalid stage acknowledgement")
            return {"checked": rows}, b""
        for field in ("step", "trial"):
            if meta.get(field) is not None:
                if not _id(meta[field]):
                    raise ValueError("invalid learner step")
                meta = {**meta, field: en.digest([agent, meta[field]])}
        if op in ("put", "backup") and "delta_from" in meta:
            base = self._base_bytes(meta["delta_from"], layer_delta.MAX_BASE)
            if base is None:
                return {"need_full": True}, b""
            payload = layer_delta.restore(base, payload, meta["digest"])
        if (op == "read" and meta.get("report_missing") is True and "trial" not in meta
                and type(meta.get("index")) is int and 0 <= meta["index"] <= cfg.n_layers
                and _id(meta.get("digest")) and not self.worker.present(self.space, meta["digest"])):
            # Only an explicit absence is distinguishable from a failed transfer.
            return {"present": False}, b""
        if op == "read" and "prefer_delta" in meta:
            # Authorize and resolve the exact trial or durable file first.
            ack, raw = self.worker.handle(self.space, op, meta, payload)
            base = self._base_bytes(meta["prefer_delta"], layer_delta.MAX_BASE)
            if base is not None:
                packed = layer_delta.pack(base, raw)
                if packed is not None:
                    return dict(ack, delta_from=meta["prefer_delta"]), packed
            return ack, raw
        if op == "stored":
            # Hash the disk file without loading it into the resident weight cache.
            digest = meta["digest"]
            if not _id(digest):
                raise ValueError("invalid backup digest")
            try:
                self.worker.read(self.space, digest)
            except FileNotFoundError:
                return {"present": False}, b""
            except ValueError:
                if self.worker.present(self.space, digest):
                    raise
                return {"present": False}, b""
            return {"present": True, "digest": digest}, b""
        if op == "backup":
            i = meta["index"]
            if type(i) is not int or not 0 <= i <= cfg.n_layers or content(payload) != meta["digest"]:
                raise ValueError("invalid backup shard")
            Stage(cfg, i, payload)
            with self.worker.lock:
                return dict(digest=self.worker._store(self.space, payload)), b""
        if reading_length is not None:
            return self.worker.handle(self.space, op, meta, payload, reading_length=reading_length)
        return self.worker.handle(self.space, op, meta, payload)

    def _call(self, agent, op, meta, payload=b""):
        if op == "read" and "trial" not in meta:
            meta = dict(meta, report_missing=True)
        if agent == self.owner:
            return self.serve(agent, op, meta, payload)
        if self.wire is None or agent not in self.capacities:
            raise ValueError("holder unavailable")
        if (op in ("read", "put", "backup") and self.capacities[agent].get("layer_codec") == layer_delta.CODEC
                and 0 <= meta["index"] < len(self.state["digests"])):
            previous = self.state["digests"][meta["index"]]
            if previous != meta["digest"]:
                base = self._base_bytes(previous, layer_delta.MAX_BASE)
                if base is not None and op == "read":
                    ack, raw = self.wire.call(agent, op, dict(meta, prefer_delta=previous), payload)
                    if "delta_from" in ack:
                        if ack["delta_from"] != previous:
                            raise ValueError("wrong layer delta base")
                        raw = layer_delta.restore(base, raw, meta["digest"])
                    return ack, raw
                if base is not None:
                    packed = layer_delta.pack(base, payload)
                    if packed is not None:
                        ack, data = self.wire.call(agent, op, dict(meta, delta_from=previous), packed)
                        if ack.get("need_full") is not True:
                            return ack, data
        return self.wire.call(agent, op, meta, payload)

    @contextmanager
    def _reuse_transfers(self):
        # A local exam, subject checks and installation can all need the same
        # immutable bytes. Never put unselected candidates into durable storage.
        with self.lock:
            self._transfers = {}
            self._inputs = {}
            self._remaining = min(16 * MIB, self.worker.budget // 4)
            try:
                yield
                # Only carry forward exact, selected layers that this reader
                # would otherwise have to download again for the next exam.
                # Never retain a rejected candidate or an unselected peer offer.
                for digest, hosts in zip(self.state["digests"], self.state["placements"], strict=True):
                    if self.owner not in hosts and digest in self._transfers:
                        try:
                            if not self.worker.present(self.space, digest):
                                self.worker.remote_bytes(self.space, digest, self._transfers[digest])
                        except FAULT:
                            pass  # An optional cache cannot turn a commit into a retry.
            finally:
                self._transfers = None
                self._inputs = None

    def _compute(self, host, operation, meta, payload, compute):
        ack, output = super()._compute(host, operation, meta, payload, compute)
        if host == self.owner or self._transfers is None or not meta.get("step"):
            return ack, output
        key = host, meta["step"], meta["index"], meta["digest"]
        if operation == "forward" and len(payload) <= self._remaining:
            self._inputs[key] = payload
            self._remaining -= len(payload)
        elif operation == "backward" and key in self._inputs:
            saved = self._inputs.pop(key)
            self._remaining += len(saved)
            # The exam may already have fetched a parent assigned entirely
            # to other hosts. Prefer those verified bytes to a disk replica.
            # Always use the worker's actual gradient for the next block.
            if ack.get("staged") is True and ack.get("parent") == meta["digest"]:
                base = self._transfers.get(meta["digest"]) or self._base_bytes(meta["digest"], self._remaining)
                if base is not None and len(base) <= self._remaining:
                    try:
                        layer = Stage(compute, meta["index"], base)
                        raw, upstream = backward_block(layer, saved, payload, meta["lr"], compute)
                        if content(raw) == ack["digest"] and upstream == output:
                            self._remember_bytes(ack["digest"], raw)
                    except FAULT:
                        pass
        return ack, output

    def _remember_bytes(self, digest, raw):
        if self._transfers is not None and len(raw) <= self._remaining and digest not in self._transfers:
            self._transfers[digest] = raw
            self._remaining -= len(raw)
        return raw

    def _read(self, index, digest, hosts):
        if digest in self._seed_digests and not self.worker.present(self.space, digest):
            with CheckpointSource(self.seed_run) as source:
                raw = source.extract(index)
            if content(raw) != digest:
                raise ValueError("packaged seed does not match signed genesis")
            return raw
        if self._transfers is not None:
            if digest in self._transfers:
                return self._transfers[digest]
            if (index < len(self.state["digests"]) and self.state["digests"][index] == digest
                    and self.owner not in self.state["placements"][index]):
                raw = self.worker.remote_bytes(self.space, digest)
                if raw is not None:
                    return self._remember_bytes(digest, raw)
        try:
            raw = super()._read(index, digest, list(hosts) + sorted(self.capacities))
        except RuntimeError as error:
            # A previous holder may have the only surviving copy. Recover
            # immutable bytes by hash without assigning it any new work.
            if self.wire is None:
                raise
            for peer in sorted(self.wire.members().keys() - self.capacities.keys()):
                try:
                    reply, raw = self.wire.call(peer, "read", self._meta(index, digest, report_missing=True))
                    if reply.get("digest") == digest and content(raw) == digest:
                        break
                    if reply.get("present") is not False or raw:
                        error = RuntimeError("unavailable or invalid layer")
                except FAULT:
                    error = RuntimeError("unavailable or invalid layer")
            else:
                raise error
        if self._transfers is not None and not self.worker.present(self.space, digest):
            return self._remember_bytes(digest, raw)
        return raw

    def _trial_block(self, state, i):
        if state["placements"][i] == [self.owner] or self._transfers is None:
            return super()._trial_block(state, i)
        digest = state["digests"][i]
        if digest in self._transfers:
            return self._transfers[digest]
        return self._remember_bytes(digest, super()._trial_block(state, i))

    def train_step(self, *args, **kwargs):
        with self._reuse_transfers():
            return super().train_step(*args, **kwargs)

    def _checked_placements(self, digests, plan):
        """One short exchange per small group, scoped to this placement only."""
        groups, checked = {}, set()
        for i, hosts in enumerate(plan):
            for host in hosts:
                if host != self.owner and self.capacities.get(host, {}).get("group_checks") is True:
                    groups.setdefault(host, []).append([i, digests[i]])
        for host, rows in groups.items():
            for start in range(0, len(rows), CHECK_GROUP):
                part = rows[start:start + CHECK_GROUP]
                if len(part) < 2 or sum(weight_bytes(self.config, i) for i, _ in part) > CHECK_BYTES:
                    continue
                try:
                    ack, _ = self._call(host, "checks", dict(config=self.config.to_dict(), rows=part))
                    if ack.get("checked") == part:
                        checked.update((host, i) for i, _ in part)
                except TimeoutError:
                    raise  # Do not amplify a timeout into many more calls.
                except FAULT:
                    pass  # Missing stages still get individual checks and repair.
        return checked

    def _install(self, index, digest, data, hosts):
        # A new assignment may already have the exact file from a backup,
        # a previous transfer or its own selected revision. Check it in place.
        if content(data) != digest:
            raise ValueError("wrong shard for assignment")
        for host in hosts:
            if host != self.owner:
                try:
                    ack, _ = self._call(host, "check", self._meta(index, digest))
                    if ack.get("digest") == digest:
                        continue
                except TimeoutError:
                    # Do not start a 90-second upload to an unresponsive holder.
                    raise
                except FAULT:
                    pass
            super()._install(index, digest, data, [host])

    def _local(self, state):
        if "_head" in state:
            return state["_head"]
        digest = state["digests"][0]
        if self.owner in state["placements"][0] and self.worker.present(self.space, digest):
            with self.worker.lock:
                return self.worker._load(self.space, digest, self.config, 0)
        # A new computer can be assigned the tied ends before it has fetched
        # their actual bytes. Inspect a temporary copy before installing them.
        return Stage(self.config, 0, self._read(0, digest, state["placements"][0]))

    def discover(self, *, target=None):
        # Membership is wider than placement. A returning participant can
        # fetch history and layers while the current group continues working.
        revision = self.tip if target is None else target
        capacities = {self.owner: self._call(self.owner, "capacity", {})[0]}
        if self.wire:
            capacities.update((peer, row) for peer, row in self.wire.members().items()
                              if row["tip"] == revision)
        self.capacities = capacities
        return capacities

    def _plan(self, config, nodes=None):
        nodes = self.discover() if nodes is None else nodes
        budgets = {k: v["budget"] for k, v in nodes.items() if not self.worker.training or v["training"]}
        # This is a storage assignment only. Any participant can run the tied ends.
        heads = sorted(budgets, key=lambda k: (-budgets[k], k))
        for copies in ([self.copies] if self.copies else ([2, 1] if len(heads) >= 3 else [1])):
            for tied in heads:
                try:
                    return placement(config, tied, budgets, copies)
                except ValueError:
                    continue
        raise ValueError("insufficient shared memory to place every layer")

    def _protect(self, state):
        """One additional disk copy when a second resident copy does not fit."""
        if len(self.capacities) < 2:
            return False
        for i, hosts in enumerate(state["placements"]):
            if len(hosts) > 1:
                continue
            candidates = sorted(set(self.capacities) - set(hosts))
            backup = candidates[i % len(candidates)]
            digest = state["digests"][i]
            receipt, _ = self._call(backup, "stored", self._meta(i, digest))
            if receipt.get("present") is True and receipt.get("digest") == digest:
                continue
            data = self._read(i, digest, hosts)
            ack, _ = self._call(backup, "backup", self._meta(i, digest), data)
            if ack.get("digest") != digest:
                raise ValueError("missing backup acknowledgement")
        return True

    def _trim(self, old):
        keep, remote = [], []
        for digest, hosts in zip(self.state["digests"], self.state["placements"], strict=True):
            (keep if self.owner in hosts else remote).append(digest)
        self.worker.handle(self.space, "trim", {"keep": keep, "keep_remote": remote})

    def retain_for_peer(self):
        """A peer may now depend on our copy, even after its presence lease expires."""
        with self.worker.lock:
            self._publication = None
            if self._receipt.is_file() and not self._receipt.is_symlink():
                self._receipt.unlink()
                _sync_directory(self.root)

    def _solo(self):
        return (set(self.capacities) == {self.owner}
                and (self.wire is None or not self.wire.members() and not self.wire.pending))

    def _publish_weights(self, candidate, trial, staged, head):
        # A digest alone cannot distinguish our files from a peer's only backup.
        # Record only files that did not exist before our local promotion.
        self._publication = None
        if self._solo() and all(row == [self.owner] for state in (candidate, trial)
                                for row in state["placements"]):
            with self.worker.lock:
                fresh = {d for d in candidate["digests"] if not self.worker.present(self.space, d)}
                super()._publish_weights(candidate, trial, staged, head)
                self._publication = (candidate, fresh)
            return
        super()._publish_weights(candidate, trial, staged, head)
        # If the tied ends are placed remotely, we already hold the exact
        # bytes for a local backup. Avoid requesting them back from the peer.
        self._remember_bytes(candidate["digests"][0], head)

    def _eligible(self, parent):
        if not self._receipt.exists():
            return {}
        if self._receipt.is_symlink() or not self._receipt.is_file() or self._receipt.stat().st_size > 1024**2:
            raise ValueError("unsafe retention receipt")
        saved = json.loads(self._receipt.read_bytes())
        body = saved["body"]
        if (en.signer(saved["signature"], RETENTION, body) != self.owner
                or body["tip"] != parent):
            return {}
        previous = self.journal.read(parent)
        if (previous["action"] not in ("train", "grow") or previous["author"] != self.owner
                or not set(body["files"]).issubset(previous["digests"])):
            return {}
        return body["files"]

    def _compact(self, candidate):
        # _select already made the new pointer durable. A maintenance failure
        # must never turn an accepted update into a retry of the same lesson.
        with self.worker.lock:
            publication, self._publication = self._publication, None
            if publication is None or publication[0] is not candidate:
                return
            try:
                temporary = self._receipt.with_suffix(".tmp")
                if (not self._solo() or self.path.is_symlink() or self.root.is_symlink() or self._receipt.is_symlink()
                        or temporary.is_symlink() or temporary.exists() and (
                            not temporary.is_file() or temporary.stat().st_nlink != 1)):
                    return
                saved = json.loads(self.path.read_bytes())
                if (en.signer(saved["signature"], POINTER, saved["body"]) != self.owner
                        or saved["body"]["tip"] != self.tip):
                    return
                selected = self.journal.read(self.tip)
                if selected["action"] not in ("train", "grow") or selected["author"] != self.owner:
                    return
                for i, digest in enumerate(selected["digests"]):
                    Stage(self.config, i, self.worker.read(self.space, digest))
                previous = self._eligible(selected["previous"])
                current = set(selected["digests"])
                fresh = {d: self.worker._history_stamp(self.space, d) for d in publication[1]}
                fresh.update({d: stamp for d, stamp in previous.items() if d in current})
                receipt = dict(tip=self.tip, files=fresh)
                _durable_json(self._receipt, dict(body=receipt, signature=en.sign(self.key, RETENTION, receipt)))
                # Baseline files can still be needed for independent scoring by
                # another participant after the next solo update.
                if self.study_guard and self.study_guard.baseline_tip:
                    current.update(self.journal.read(self.study_guard.baseline_tip)["digests"])
                obsolete = {d: stamp for d, stamp in previous.items()
                            if d not in current and d not in self._seed_digests}
                if obsolete:
                    parent = selected["previous"]
                    self.study_records.preserve(self, parent, self.journal.read(parent))
                self.worker._retire_history(self.space, obsolete)
            except FAULT:
                return

    def install_tested_layer(self, parent, plan, block, cancel):
        """Publish only the tested identity block. No experimental training is signed."""
        with self.lock:
            cfg = replace(self.config, n_layers=self.config.n_layers + 1)
            if (self.tip != parent or not self.worker.training or cancel.is_set()
                    or block != self._new_block(cfg, cfg.n_layers, int(parent[7:23], 16))):
                raise ValueError("layer trial no longer matches the selected model")
            peak = self.state["growth_peak"] + 1
            if not self._solo():
                return self._grow(1, plan, peak)
            # Keep eligibility for earlier solo files without ever classifying an
            # existing file as new. A peer can invalidate the receipt at any time.
            with self.worker.lock:
                digest = content(block)
                fresh = set() if self.worker.present(self.space, digest) else {digest}
                result = self._grow(1, plan, peak)
                self._publication = (self.state, fresh)
                self._compact(self.state)
                return result

    def _select(self, tip, body, plan, protected):
        changed = self.tip != tip
        if self.tip != tip or not self.path.exists():
            pointer = dict(tip=tip)
            _durable_json(self.path, dict(body=pointer, signature=en.sign(self.key, POINTER, pointer)))
        if changed:
            self.superseded.append(self.tip)
        self.state = dict(body, placements=plan)
        self.tip, self.ready, self.backed_up = tip, True, protected
        self._trim(plan)
        if changed:
            # The independent gate may have streamed stages from several
            # holders. Preserve its exact result while they are still known,
            # even if this participant has only part of the selected model.
            guard = self.study_guard or getattr(self, "network_guard", None)
            scores = guard.selected_scores(self.state) if guard else None
            if scores is not None:
                try:
                    self.study_records.save(self, tip, scores)
                except FAULT:
                    pass  # The maintenance pass requires a durable retry.
        return self.describe()

    def _commit(self, state, action, **evidence):
        protected = self._protect(state)
        if action == "rebalance":
            return self._select(self.tip, self.state, state["placements"], protected)
        tip, body = self.journal.append(self.tip, state, action, self.key, **evidence)
        result = self._select(tip, body, state["placements"], protected)
        if action == "train":
            self._score = body["loss"]
            self._compact(state)
        if self.wire:
            self.wire.announce(tip, self.journal.raw(tip))
        return result

    def rebalance(self):
        with self.lock:
            previous = self.state
            try:
                result = super().rebalance()
                if previous is self.state:
                    self.backed_up = self._protect(self.state)
                self.ready = True
                return result
            except FAULT:
                self.backed_up = self.ready = False
                raise

    @torch.no_grad()
    def _evaluate(self, state, windows):
        """Independently score all held-out tokens. Stream one block at a time in bounded groups."""
        cfg = self.config
        width = cfg.context_length
        batch = max(1, min(32, 4096 // width, (4*MIB) // (cfg.vocab_size * width),
                           (4*MIB) // (cfg.n_heads * width * width)))
        limit = max(batch, (16*MIB) // (4 * cfg.d_model * width))
        def score(group):
            head = self._local(state)
            hidden = [head.embed(ids) for ids, _ in group]
            for i in range(1, cfg.n_layers + 1):
                data = (self._trial_block(state, i) if "_trial" in state else
                        self._read(i, state["digests"][i], state["placements"][i]))
                block = Stage(cfg, i, data)
                for j, x in enumerate(hidden):
                    hidden[j] = block(x)
                del block, data
            loss = 0.
            for x, (_, labels) in zip(hidden, group):
                logits = head.project(x)
                loss += float(F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum"))
            return loss

        loss, count = 0., 0
        group = []
        for ids, labels in windows():
            count += labels.numel()
            if group and group[-1][0].size(0) < batch and group[-1][0].size(1) == ids.size(1):
                inputs, targets = group[-1]
                group[-1] = torch.cat((inputs, ids)), torch.cat((targets, labels))
            else:
                group.append((ids, labels))
            if len(group) * batch >= limit:
                loss += score(group)
                group = []
        if group:
            loss += score(group)
        if not count or not math.isfinite(loss):
            raise ValueError("invalid shared model evaluation")
        return loss / count

    def _measure(self, state):
        return self._evaluate(state, _holdout(self.validation, self.config.context_length, Event(), lambda _: None, 1))

    def adopt(self, tip, body):
        """Do not install an advertised result until its exact weights pass a local exam."""
        with self._reuse_transfers():
            if rank(tip, body) >= rank(self.tip, self.state):
                return False
            if self.study_guard and (self.tip, tip) in self.study_guard.declined:
                return False
            old, previous_hosts = self.config, self.capacities
            try:
                # A newer branch can have a higher loss than our shorter one.
                # It must still beat the actual pinned seed on our full holdout.
                compare_seed = body["loss"] is not None and (
                    self._score is None or body["loss"] > self._score)
                if compare_seed and self._seed_score is None:
                    self.config = self.base
                    seed = self.journal.read(self.space)
                    baseline = self._measure(dict(seed, placements=[[self.owner] for _ in seed["digests"]]))
                    if not math.isfinite(baseline):
                        raise ValueError("invalid seed evaluation")
                    self._seed_score = baseline
                self.config = checked_config(body["config"])
                plan = self._plan(self.config, self.discover(target=tip))
                candidate = dict(body, placements=plan)
                if body["loss"] is not None:
                    # Check the small subject probes first. A failed gate
                    # already rules out adoption. Passing still requires
                    # the complete original exam on these exact weights.
                    if self.study_guard and not self.study_guard.accepts(self, candidate):
                        self.study_guard.decline(self.tip, tip, candidate.get("_failed", ()))
                        return False
                    measured = self._measure(candidate)
                    if (not math.isfinite(measured) or abs(measured - body["loss"]) > LOSS_TOLERANCE
                            or compare_seed and measured >= self._seed_score
                            or not compare_seed and measured > self._score + LOSS_TOLERANCE):
                        raise ValueError("incoming model failed local evaluation")
                    if self.study_guard and self._score is not None and measured > self._score + LOSS_TOLERANCE:
                        self.study_guard.decline(self.tip, tip)
                        return False
                # Verify every hash even if the claimed growth carries no training score.
                checked = self._checked_placements(body["digests"], plan)
                for i, digest in enumerate(body["digests"]):
                    raw = self._read(i, digest, plan[i])
                    Stage(self.config, i, raw)
                    self._install(i, digest, raw, [host for host in plan[i] if (host, i) not in checked])
                protected = self._protect(candidate)
                self._select(tip, body, plan, protected)
                if body["loss"] is not None:
                    self._score = measured
                return True
            finally:
                if self.tip != tip:
                    self.config = old
                    self.capacities = previous_hosts
