"""Pipeline parallelism for a single model. No full decoder, optimizer or peer socket."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
import secrets
import threading

import torch
from torch.nn import functional as F

from . import enrollment as en
from .checkpoint_sync import _durable_json
from .generations import _id
from .identity import load_identity, public_key_bytes, agent_id_from_public_key
from .learning_control import exclusive
from .parallel_layers import CheckpointSource, Stage, identity_block, initial, stages, weight_bytes
from .parallel_worker import (Worker, MAX_PACKET, MAX_BATCH, MAX_TOKENS, MIB, checked_config,
                              content, decode, encode, updated)
from .tokenizer import ByteBPETokenizer, EOS_ID

DOMAIN = "velveteen-distributed-decoder-v1"
FAULT = (OSError, RuntimeError, ValueError, KeyError, TypeError, OverflowError)


class MissingWeights(RuntimeError):
    """Every contacted holder explicitly lacked these immutable bytes."""


def placement(config, owner, budgets, copies=1):
    """Plan tied local ends and equal-sized decoder blocks across heterogeneous machines.

    Reserve the minimum number of copies first. Assign each machine its share of the
    remaining equal-sized slots, then match the largest remaining counts first.
    """
    cfg = checked_config(config.to_dict())
    if (type(copies) is not int or copies < 1 or copies > 32 or owner not in budgets
            or any(type(v) is not int or v < 1 for v in budgets.values())):
        raise ValueError("invalid pipeline capacity")
    head, block = weight_bytes(cfg, 0), weight_bytes(cfg, 1)
    if max(head, block) + 4096 > MAX_PACKET:
        raise ValueError("one stage exceeds the 64 MiB message limit")
    if budgets[owner] < head:
        raise ValueError("the initiating computer must fit the tied embedding and final norm")
    count = min(copies, len(budgets))
    ends = [owner]
    slots = {k: min(cfg.n_layers, v // block) for k, v in budgets.items()}
    cost = lambda k: slots[k] - min(cfg.n_layers, (budgets[k] - head) // block)
    ends.extend(sorted((k for k in budgets if k != owner and budgets[k] >= head),
                       key=lambda k: (cost(k), -budgets[k], k))[:count - 1])
    if len(ends) != count:
        raise ValueError("insufficient memory for requested embedding replicas")
    for k in ends:
        slots[k] -= cost(k)
    if sum(slots.values()) < cfg.n_layers * count:
        raise ValueError("insufficient distributed weight memory for all stages and requested copies")
    take = Counter()
    for _ in range(cfg.n_layers * count):
        peer = min((k for k in slots if take[k] < slots[k]),
                   key=lambda k: (take[k] + (k in ends) > 0,
                                  (take[k]*block + head*(k in ends))/budgets[k], k))
        take[peer] += 1
    primaries = Counter([owner])
    plan = [ends]
    for _ in range(cfg.n_layers):
        row = sorted((k for k in take if take[k]), key=lambda k: (-take[k], k))[:count]
        row.sort(key=lambda k: (primaries[k], k))
        primaries[row[0]] += 1
        take.subtract(row)
        plan.append(row)
    # Once every layer has a host, additional otherwise idle computers can keep
    # standby copies. A fixed-size model cannot use more primaries than stages.
    busy = {k for row in plan for k in row}
    for k in sorted(set(budgets) - busy):
        candidates = [i for i in stages(cfg) if weight_bytes(cfg, i) <= budgets[k]]
        if candidates:
            plan[min(candidates, key=lambda i: (len(plan[i]), i == 0, i))].append(k)
    return plan


def _model_id(config, tokenizer_id, digests):
    return en.digest([DOMAIN, config.to_dict(), tokenizer_id, digests])


class Pipeline:
    """One locally initiated training/inference session. This process owns the signed
    manifest, tokenizer and tied ends. It never needs a dense decoder in memory.
    """

    def __init__(self, root: Path, identity: Path, worker: Worker, wire=None, *, copies=1,
                 progressive=False):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise ValueError("unsafe session directory")
        self.path = self.root / "head.json"
        self.key = load_identity(identity)
        self.owner = agent_id_from_public_key(public_key_bytes(self.key))
        self.wire, self.worker, self.copies = wire, worker, copies
        self.progressive = progressive
        if wire is not None and wire.agent_id != self.owner:
            raise ValueError("wire identity differs from session owner")
        self.state = self.tip = None
        self.lock = threading.RLock()
        self.capacities = {}
        self.last = {}
        self.study_guard = None

    def _call(self, agent, op, meta, payload=b""):
        if agent == self.owner:
            return self.worker.handle(agent, op, meta, payload)
        if self.wire is None:
            raise RuntimeError("Holochain is disconnected")
        return self.wire.call(agent, op, meta, payload)

    def discover(self):
        capacities = {self.owner: self._call(self.owner, "capacity", {})[0]}
        if self.wire is not None:
            for peer in sorted(self.wire.refresh()):
                if peer == self.owner or not _id(peer):
                    continue
                try:
                    row, _ = self.wire.call(peer, "capacity", {}, timeout=4)
                    if (type(row.get("budget")) is int and 0 < row["budget"] <= 2**50
                            and type(row.get("training")) is bool):
                        capacities[peer] = row
                except FAULT:
                    continue
        self.capacities = capacities
        return capacities

    def _plan(self, config, nodes=None):
        if nodes is None:
            nodes = self.discover()
        # A session intended to train must not silently forward a training
        # activation to an inference-only participant.
        budgets = {k: row["budget"] for k, row in nodes.items() if not self.worker.training or row["training"]}
        if self.copies == 0:
            if len(budgets) >= 3:
                try:
                    return placement(config, self.owner, budgets, 2)
                except ValueError:
                    pass
            return placement(config, self.owner, budgets, 1)
        return placement(config, self.owner, budgets, self.copies)

    def _meta(self, index, digest, **more):
        return dict(config=self.config.to_dict(), index=index, digest=digest, **more)

    def _install(self, index, digest, data, hosts):
        if content(data) != digest:
            raise ValueError("wrong shard for assignment")
        for host in hosts:
            ack, _ = self._call(host, "put", self._meta(index, digest), data)
            if ack.get("digest") != digest:
                raise ValueError("invalid storage acknowledgement")

    def _read(self, index, digest, hosts):
        # A former local assignment may still have the exact bytes on disk.
        # Prefer verified local history and active replicas over a lost holder.
        missing = True
        for host in dict.fromkeys([self.owner] + sorted(hosts, key=lambda p: p not in self.capacities)):
            try:
                reply, payload = self._call(host, "read", self._meta(index, digest))
                if reply.get("digest") == digest and content(payload) == digest:
                    return payload
                missing &= reply.get("present") is False and not payload
            except FAULT:
                missing = False
        error = MissingWeights if missing else RuntimeError
        raise error(f"stage {index} unavailable from all known holders")

    def _event(self, tip):
        if not _id(tip):
            raise ValueError("invalid pipeline journal ID")
        event = json.loads((self.root / (tip[7:] + ".json")).read_bytes())
        body = event["body"]
        if en.digest(event) != tip or en.signer(event["signature"], DOMAIN, body) != self.owner:
            raise ValueError("invalid pipeline journal signature")
        cfg = checked_config(body["config"])
        hashes, plan = body["digests"], body["placements"]
        if (len(hashes) != cfg.n_layers + 1 or not all(_id(h) for h in hashes)
                or len(plan) != len(hashes) or plan[0][0] != self.owner
                or any(not row or len(set(row)) != len(row) or not all(_id(k) for k in row) for row in plan)
                or body["model_id"] != _model_id(cfg, body["tokenizer_id"], hashes)):
            raise ValueError("invalid pipeline manifest")
        return body

    def _commit(self, state, action, **evidence):
        body = dict(state, action=action, evidence=evidence, previous=self.tip,
                    model_id=_model_id(self.config, self.tokenizer.tokenizer_id, state["digests"]))
        event = dict(body=body, signature=en.sign(self.key, DOMAIN, body))
        tip = en.digest(event)
        with exclusive(self.root / "journal.lock", wait=True):
            current = json.loads(self.path.read_bytes())["tip"] if self.path.exists() else None
            if current != self.tip:
                raise ValueError("another session changed the current model")
            record = self.root / (tip[7:] + ".json")
            if not record.exists():
                _durable_json(record, event)
            self._event(tip)
            _durable_json(self.path, {"tip": tip})
        self.state, self.tip = body, tip
        return self.describe()

    def _initialize(self, config, tokenizer, factory, **source):
        with self.lock:
            if self.path.exists() or self.state is not None:
                raise ValueError("this session already has a model, use restore")
            self.config = checked_config(config.to_dict())
            if tokenizer.vocab_size != self.config.vocab_size:
                raise ValueError("tokenizer vocabulary mismatch")
            self.tokenizer = tokenizer
            plan = self._plan(config)
            hashes = []
            for index in stages(config):
                data = factory(index)
                hashes.append(content(data))
                self._install(index, hashes[-1], data, plan[index])
                del data
            with exclusive(self.root / "journal.lock", wait=True):
                if self.path.exists():
                    raise ValueError("another session created the model")
                saved = self.root / "tokenizer.json"
                if saved.exists():
                    if ByteBPETokenizer.load(saved).tokenizer_id != tokenizer.tokenizer_id:
                        raise ValueError("existing tokenizer mismatch")
                else:
                    tokenizer.save(saved)
            state = dict(digests=hashes, config=config.to_dict(), tokenizer_id=tokenizer.tokenizer_id,
                         generation=0, placements=plan, source=source, growth_peak=1)
            return self._commit(state, "initialize")

    def import_run(self, run: Path):
        run = Path(run)
        with CheckpointSource(run) as source:
            tokenizer = ByteBPETokenizer.load(run / "tokenizer.json")
            if tokenizer.tokenizer_id != source.tokenizer_id:
                raise ValueError("incorrect checkpoint tokenizer")
            return self._initialize(source.config, tokenizer, source.extract,
                                    checkpoint=source.checkpoint_id, weights=source.weight_sha256)

    def initialize(self, config, tokenizer, seed=17):
        return self._initialize(config, tokenizer, lambda i: initial(config, i, seed), seed=seed)

    def restore(self):
        with self.lock:
            tip = json.loads(self.path.read_bytes())["tip"]
            state = self._event(tip)
            tok = ByteBPETokenizer.load(self.root / "tokenizer.json")
            if state["tokenizer_id"] != tok.tokenizer_id:
                raise ValueError("pipeline tokenizer mismatch")
            self.tokenizer, self.config = tok, checked_config(state["config"])
            self.state, self.tip = state, tip
            return self.describe()

    def describe(self):
        with self.lock:
            if self.state is None:
                raise ValueError("load a model first")
            fields = ("placements", "model_id", "generation", "digests", "source", "tokenizer_id")
            weights = [weight_bytes(self.config, i) for i in stages(self.config)]
            assignments = Counter()
            for n, holders in zip(weights, self.state["placements"], strict=True):
                for peer in holders:
                    assignments[peer] += n
            return dict(**{k: deepcopy(self.state[k]) for k in fields}, weights=weights,
                        layers=self.config.n_layers, growth_peak=self.state["growth_peak"],
                        weight_bytes=sum(weights), assigned_bytes=dict(assignments),
                        replica_bytes=sum(assignments.values()) - sum(weights),
                        capacity_bytes=sum(c["budget"] for c in self.capacities.values()),
                        owner=self.owner, revision=self.tip)

    def _checked_placements(self, digests, plan):
        return set()  # The explicit CLI protocol checks one stage at a time.

    def _place(self, state, plan):
        checked = self._checked_placements(state["digests"], plan)
        for i, (digest, old, target) in enumerate(zip(state["digests"], state["placements"], plan, strict=True)):
            missing = []
            for peer in target:
                if (peer, i) in checked:
                    continue
                try:
                    if peer in old and self._call(peer, "check", self._meta(i, digest))[0]["digest"] == digest:
                        continue
                except FAULT:
                    pass
                missing.append(peer)
            if missing:
                self._install(i, digest, self._read(i, digest, old), missing)
        return dict(state, placements=plan)

    def _trim(self, old):
        for peer in {p for row in old for p in row}:
            if peer not in self.capacities:
                continue
            keep = [h for h, row in zip(self.state["digests"], self.state["placements"]) if peer in row]
            try:
                self._call(peer, "trim", {"keep": keep})
            except FAULT:
                pass  # Cache eviction is advisory. Durable historical bytes stay intact.

    def rebalance(self):
        with self.lock:
            old = self.state["placements"]
            plan = self._plan(self.config)
            hosts = len({peer for row in plan for peer in row})
            extra = min(hosts - self.state["growth_peak"], 4096 - self.config.n_layers, 32)
            if self.progressive and extra > 0:
                # Growth may not consume the last space needed for a second copy.
                # A partially filled cluster still benefits from redistribution.
                while extra:
                    try:
                        larger = self._plan(replace(self.config, n_layers=self.config.n_layers + extra),
                                            self.capacities)
                    except ValueError:
                        larger = []
                    if larger and min(map(len, larger)) >= min(map(len, plan)):
                        return self._grow(extra, larger, self.state["growth_peak"] + extra)
                    extra -= 1
            candidate = self._place(self.state, plan)
            if plan != old:
                self._commit(candidate, "rebalance")
            self._trim(old)
            return self.describe()

    def grow(self, extra=1):
        with self.lock:
            if type(extra) is not int or not 1 <= extra <= 4096 - self.config.n_layers:
                raise ValueError("invalid number of additional layers")
            plan = self._plan(replace(self.config, n_layers=self.config.n_layers + extra))
            return self._grow(extra, plan, self.state["growth_peak"])

    _new_block = staticmethod(identity_block)

    def _grow(self, extra, plan, peak):
        old, cfg = self.state, self.config
        seed = int(self.tip[7:23], 16)
        self.config = replace(cfg, n_layers=cfg.n_layers + extra)
        try:
            hashes = list(old["digests"])
            self._place(old, plan[:len(hashes)])
            for i in range(len(hashes), len(plan)):
                data = self._new_block(self.config, i, seed)
                hashes.append(content(data))
                self._install(i, hashes[-1], data, plan[i])
            candidate = dict(old, config=self.config.to_dict(), placements=plan, digests=hashes,
                             growth_peak=peak)
            result = self._commit(candidate, "grow", layers_added=extra, seed=seed)
        finally:
            if self.state is old:
                self.config = cfg
        self._trim(old["placements"])
        return result

    def rollback(self):
        with self.lock:
            previous = self.state["previous"]
            while previous is not None:
                saved = self._event(previous)
                if saved["model_id"] != self.state["model_id"]:
                    old, cfg = self.state, self.config
                    self.config = checked_config(saved["config"])
                    try:
                        restored = self._place(saved, self._plan(self.config))
                        restored["growth_peak"] = old["growth_peak"]
                        result = self._commit(restored, "rollback", restored=previous)
                    finally:
                        if self.state is old:
                            self.config = cfg
                    self._trim(old["placements"])
                    return result
                previous = saved["previous"]
            raise ValueError("no prior weights to restore")

    def _local(self, state):
        if "_head" in state:
            return state["_head"]
        digest = state["digests"][0]
        with self.worker.lock:
            return self.worker._load(self.owner, digest, self.config, 0)

    def _compute(self, host, operation, meta, payload, compute):
        if compute is self.config:
            return self._call(host, operation, meta, payload)
        if host != self.owner:
            raise ValueError("cannot transfer extended activations")
        return self.serve(host, operation, meta, payload, reading_length=compute.context_length)

    def _blocks(self, state, x, step, route, failed, compute=None):
        compute = compute or self.config
        for i in range(1, self.config.n_layers + 1):
            h, peers = state["digests"][i], state["placements"][i]
            payload = encode(x)
            for host in peers:
                if host in failed:
                    continue
                try:
                    ack, output = self._compute(host, "forward", self._meta(i, h, step=step,
                                                trial=state.get("_trial")), payload, compute)
                    if ack["digest"] != h:
                        raise ValueError("wrong forward revision")
                    x = decode(output, compute, x.shape)
                    route[i] = host
                    break
                except FAULT:
                    failed.add(host)
            else:
                raise RuntimeError(f"stage {i} has no responsive, valid replica")
        return x

    def _validate_batch(self, ids):
        if (ids.ndim != 2 or not 1 <= ids.size(0) <= MAX_BATCH or not 1 <= ids.size(1) <= self.config.context_length
                or ids.numel() > MAX_TOKENS or ids.numel()*self.config.vocab_size > 16*MIB
                or ids.numel()*self.config.d_model > 2*MIB):
            raise ValueError("batch exceeds decoder limits")

    @torch.no_grad()
    def _predict(self, state, ids, failed):
        self._validate_batch(ids)
        head = self._local(state)
        x = self._blocks(state, head.embed(ids), None, {}, failed)
        return head.project(x)

    def logits(self, ids):
        with self.lock:
            return self._predict(self.state, ids, set())

    def generate(self, prompt, max_new_tokens=16, *, temperature=0.0, seed=17, cancel=None):
        """Keep all tokens in a reply on one signed revision. Sampling is local."""
        if (not isinstance(prompt, str) or not prompt or not 1 <= max_new_tokens <= 512
                or not math.isfinite(temperature) or not 0 <= temperature <= 2):
            raise ValueError("invalid generation arguments")
        with self.lock:
            ids = self.tokenizer.encode(prompt, add_bos=True)
            result, failed = [], set()
            rng = torch.Generator().manual_seed(seed)
            for _ in range(max_new_tokens):
                if cancel is not None and cancel.is_set():
                    break
                seq = torch.tensor([ids[-self.config.context_length:]], dtype=torch.long)
                logits = self._predict(self.state, seq, failed)[0, -1]
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite logits")
                next_id = (int(torch.multinomial((logits/temperature).softmax(-1), 1, generator=rng))
                           if temperature else int(logits.argmax()))
                if next_id == EOS_ID:
                    break
                ids.append(next_id)
                result.append(next_id)
            return self.tokenizer.decode(result)

    def _evaluate(self, state, windows):
        loss, n, failed = 0., 0, set()
        for ids, labels in windows():
            logits = self._predict(state, ids, failed)
            loss += float(F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum"))
            n += labels.numel()
        if not n or not math.isfinite(loss):
            raise ValueError("invalid holdout")
        return loss / n

    def _trial_block(self, state, i):
        """Only the computer that computed this attempt may serve its new block."""
        host, = state["placements"][i]
        digest = state["digests"][i]
        try:
            ack, raw = self._call(host, "read", self._meta(i, digest, trial=state["_trial"]))
        except FAULT as exc:
            raise RuntimeError(f"stage {i} unavailable for evaluation") from exc
        if ack.get("digest") != digest or content(raw) != digest:
            raise ValueError("invalid candidate block")
        return raw

    def _publish_weights(self, candidate, trial, staged, head):
        """Promote in forward order. No replica or backup sees a rejected trial."""
        for i in range(1, self.config.n_layers + 1):
            host, = trial["placements"][i]
            digest = candidate["digests"][i]
            copies = [peer for peer in candidate["placements"][i] if peer != host]
            if copies or host != self.owner:
                # Check even single-copy remote results before signing.
                block = self._trial_block(trial, i)
                Stage(self.config, i, block)
                self._install(i, digest, block, copies)
                del block
            if i in staged:
                ack, _ = self._call(host, "promote", self._meta(i, digest, trial=trial["_trial"]))
                if ack.get("digest") != digest:
                    raise ValueError("invalid candidate promotion")
        self._install(0, candidate["digests"][0], head, candidate["placements"][0])

    def train_step(self, ids, targets, *, lr=.01, holdout=None, provenance=None, cancel=None, subject=None,
                   prefix=None):
        """Distributed reverse-mode SGD. The CLI always requires an independent holdout.

        Low-level experiments may omit holdout for direct numerical comparisons.
        No training action here changes the separate desktop or pilot lineage.
        """
        with self.lock, torch.enable_grad():
            if not self.worker.training:
                raise ValueError("training requires opt-in")
            if ((subject is not None and self.study_guard is None)
                    or (self.study_guard is not None and holdout is None)):
                raise ValueError("mixed training requires both independent checks")
            self._validate_batch(ids)
            if ids.shape != targets.shape or targets.dtype != torch.long:
                raise ValueError("expected next-token labels")
            if type(lr) not in (int, float) or not 0 < lr <= 1:
                raise ValueError("invalid learning rate")
            step = en.digest([self.tip, secrets.token_hex(24)])
            state = self.state
            compute = self.config
            if prefix is not None:
                width = self.config.context_length
                if (holdout is None or ids.shape != (1, width) or prefix.ndim != 2 or prefix.size(0) != 1
                        or not 0 < prefix.size(1) <= min(256 - width, 3 * width)
                        or any(hosts != [self.owner] for hosts in state["placements"])):
                    raise ValueError("invalid local reading prefix")
                compute = replace(self.config, context_length=width + prefix.size(1))
            before = self._evaluate(state, holdout) if holdout is not None else None
            route = {}
            try:
                head = deepcopy(self._local(state))
                embedded = head.embed(ids)
                if prefix is not None:
                    embedded = torch.cat([*(head.embed(part) for part in prefix.split(width, dim=1)), embedded], dim=1)
                activation = self._blocks(state, embedded.detach(), step, route, set(), compute).requires_grad_()
                # Only the usual next-token targets contribute to the loss. The
                # causal prefix supplies earlier keys and values at every block.
                predictions = head.project(activation[:, -ids.size(1):])
                loss = F.cross_entropy(predictions.flatten(0, 1), targets.flatten())
                if not torch.isfinite(loss):
                    raise ValueError("invalid training loss")
                loss.backward()
                gradient = activation.grad
                digests = list(state["digests"])
                staged = set()
                for i in range(self.config.n_layers, 0, -1):
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("training cancelled")
                    host = route[i]
                    ack, payload = self._compute(host, "backward", self._meta(i, digests[i], step=step, lr=lr,
                                                  stage=True), encode(gradient), compute)
                    if ack["parent"] != digests[i] or not _id(ack["digest"]):
                        raise ValueError("mismatched backward revision")
                    gradient = decode(payload, compute, embedded.shape)
                    digests[i] = ack["digest"]
                    if ack.get("staged") is True:
                        staged.add(i)
                embedded.backward(gradient)
                payload = updated(head, lr)
                digests[0] = content(payload)
                candidate = dict(state, digests=digests, generation=state["generation"] + 1)
                # Keep the new tied ends in the working layer. Never serialize
                # temporary routing or live tensors into a signed revision.
                trial = dict(candidate, _trial=step, _head=head,
                             placements=[[self.owner]] + [[route[i]] for i in range(1, len(digests))])
                after = self._evaluate(trial, holdout) if holdout is not None else None
                if cancel is not None and cancel.is_set():
                    raise InterruptedError("training cancelled")
                accepted = before is None or before - after >= 1e-6
                guard = self.study_guard
                if guard is None and holdout is not None:
                    network = getattr(self, "network_guard", None)
                    if network and network.network_limits:
                        guard = network  # Proposal only. No local study enrollment.
                if accepted and guard is not None:
                    accepted = guard.accepts(self, trial, subject, cancel)
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("training cancelled")
                self.last = dict(accepted=accepted, loss=float(loss.detach()), before=before, after=after,
                                 lr=lr, tokens=ids.numel(), provenance=provenance)
                if accepted:
                    self._publish_weights(candidate, trial, staged, payload)
                    self._commit(candidate, "train", **self.last)
                return self.last["loss"]
            finally:
                # A partially completed backward pass cannot publish a mixed manifest.
                for peer in set(route.values()):
                    try:
                        self._call(peer, "forget", {"step": step})
                    except FAULT:
                        pass

    def close(self):
        # The caller owns the Holochain connection and local worker lifetime.
        with self.lock:
            self.state = self.tip = None
