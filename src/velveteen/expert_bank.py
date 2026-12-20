"""Locally signed, checkpoint-specific expert selections independent of the dense optimizer."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import threading
from typing import NamedTuple

import torch
from safetensors import SafetensorError
from safetensors.torch import load, save

from . import enrollment as en, experts
from .checkpoint import load_checkpoint
from .checkpoint_sync import _durable_json, _sync_directory
from .config import ModelConfig
from .dataset import sha256_bytes
from .evolution import _check_stop, _checked_reader, _improves, _provenance, _scores
from .generations import _id
from .identity import load_identity
from .model import VelveteenLM
from .pilot_head import _revision
from .tokenizer import ByteBPETokenizer

DOMAIN = "velveteen-expert-selection-v1"
LOCAL_SLOTS = 3
MAX_BYTES = 2 * 1024**2


class Selection(NamedTuple):
    revision: str | None
    members: list
    tensors: list
    scores: list | None
    damaged: bool = False


EMPTY = Selection(None, [], [], None)


def _decoder(active, path):
    config = ModelConfig.from_dict(active["architecture"])
    tokenizer = ByteBPETokenizer.load(path / "tokenizer.json")
    with torch.random.fork_rng(devices=[]):
        model = VelveteenLM(config)
        meta = load_checkpoint(path, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    if meta["checkpoint_id"] != active["checkpoint_id"] or tokenizer.tokenizer_id != active["tokenizer_id"]:
        raise ValueError("expert decoder changed")
    return model.eval(), tokenizer


def _evaluate(model, tokenizer, tests, tensors, cancel):
    _check_stop(cancel)
    return _scores(experts.attach(model, tensors) if tensors else model, tokenizer, tests, cancel)


class ExpertBank:
    """One writer under Evolution's owner lease, with immutable snapshots for concurrent chats.

    The signed index is separate so a dense checkpoint remains loadable on older clients.
    A selection is effective only when its exact local model is the verified active one.
    """
    def __init__(self, head):
        self.head = head
        self.root = head.root / "experts"
        self.path = self.root / "selections.json"
        self.anchor = head.root / "expert-anchor.json"
        self.origin = en.digest([DOMAIN, head.origin])
        self.lock = threading.RLock()
        self._revision = self._loaded = None
        self.last = ""
        self._local_cursor = 0

    def _index(self):
        if self.root.is_symlink() or self.root.exists() and not self.root.is_dir():
            raise ValueError("unsafe expert directory")
        revision = _revision(self.path), _revision(self.anchor)
        if revision == self._revision:
            return
        if (revision[0] and not revision[1]
                or not any(revision) and getattr(self, "_history", None)):
            raise ValueError("incomplete signed expert index")
        history = [] if not revision[0] else json.loads(self.path.read_bytes())
        anchor = (dict(count=0, digest=self.origin) if not revision[1]
                  else json.loads(self.anchor.read_bytes()))
        if (not isinstance(history, list) or not isinstance(anchor, dict) or type(anchor["count"]) is not int
                or not 0 <= anchor["count"] <= len(history)
                or not anchor["count"] and anchor["digest"] != self.origin):
            raise ValueError("truncated expert journal")
        by_model, newest, tip = {}, {}, self.origin
        for index, event in enumerate(history, 1):
            body = event["body"]
            key = body["model"], body["checkpoint"]
            previous = by_model.get(key)
            if (body["previous"] != tip or en.signer(event["signature"], DOMAIN, body) != self.head.agent
                    or not _id(body["model"]) or not _id(body["checkpoint"])
                    or not 1 <= len(body["members"]) <= experts.MAX_EXPERTS
                    or len(body["dense"]) != len(self.head.evaluation)
                    or previous and body["before"] != previous[1]["scores"]
                    or not _improves(body["dense"], body["scores"])
                    or not _improves(body["before"], body["scores"])):
                raise ValueError("invalid expert selection evidence")
            slots, versions = set(), set()
            for item in body["members"]:
                local = item["agent"] == self.head.agent
                key = item["agent"], item["slot"]
                if (not _id(item["id"]) or not _id(item["agent"]) or not _id(item["dataset"])
                        or item["dataset"] in self.head.settings["evaluation"]
                        or type(item["slot"]) is not int or not 0 <= item["slot"] < (LOCAL_SLOTS if local else 1)
                        or key in slots or item["id"] in versions or not _improves(body["dense"], item["individual"])):
                    raise ValueError("invalid expert roster")
                if not local:
                    order = item["order"]
                    if not _id(order[1]) or len(order) != 2:
                        raise ValueError("invalid expert revision")
                    newest[item["agent"]] = max(order, newest.get(item["agent"], []))
                slots.add(key)
                versions.add(item["id"])
            tip = en.digest(event)
            by_model[(body["model"], body["checkpoint"])] = (tip, body)
            if index == anchor["count"] and tip != anchor["digest"]:
                raise ValueError("expert journal does not match its anchor")
        if revision != (_revision(self.path), _revision(self.anchor)):
            raise ValueError("expert journal changed during verification")
        # A reader can see the new signed tip just before the anchor write.
        # Only the next writer repairs a lagging anchor.
        self._history, self._by_model, self._tip, self._newest = history, by_model, tip, newest
        self._revision = revision[0], _revision(self.anchor)
        self._loaded = None

    def _shard_path(self, digest):
        if not _id(digest):
            raise ValueError("invalid expert digest")
        return self.root / (digest[7:] + ".safetensors")

    def snapshot(self, active):
        return deepcopy(self._snapshot(active))

    def _snapshot(self, active):
        """Never serve an untested subset of a damaged mixture. Dense chat remains usable."""
        with self.lock:
            try:
                self._index()
                record = self._by_model.get((active["model_id"], active["checkpoint_id"]))
                if record is None:
                    return EMPTY
                revision, body = record
                paths = [self._shard_path(item["id"]) for item in body["members"]]
                key = revision, tuple(_revision(path) for path in paths)
                if self._loaded and key == self._loaded[0]:
                    return self._loaded[1]
                tensors = []
                for item, path, stat in zip(body["members"], paths, key[1]):
                    if not stat or not 1 <= stat[2] <= MAX_BYTES:
                        raise ValueError("missing or oversized expert")
                    payload = path.read_bytes()
                    if "sha256:" + sha256_bytes(payload) != item["id"]:
                        raise ValueError("expert bytes changed")
                    tensors.append(load(payload))
                if key[1] != tuple(_revision(path) for path in paths):
                    raise ValueError("expert changed while reading")
                selection = Selection(revision, body["members"], tensors, body["scores"])
                self._loaded = key, selection
                return selection
            except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError, RuntimeError,
                    RecursionError, OverflowError, SafetensorError):
                return EMPTY._replace(damaged=True)

    def summary(self, active, snapshot=None):
        snap = snapshot or self._snapshot(active)
        local = sum(item["agent"] == self.head.agent for item in snap.members)
        return dict(active=len(snap.members), local=local, peers=len(snap.members) - local,
                    top_k=min(experts.TOP_K, len(snap.members)), capacity=experts.MAX_EXPERTS,
                    revision=snap.revision, damaged=snap.damaged, scores=deepcopy(snap.scores),
                    message="Expert verification failed. Using the base model." if snap.damaged else self.last)

    def _selection(self, active):
        selected = self.snapshot(active)
        if selected.damaged:
            raise ValueError("restore the local expert history and shards before resuming training")
        return selected

    def _save(self, active, members, dense, before, scores, cancel, *, payload=None):
        # The worker owns the entire lineage. Lock only the short local commit, never training.
        with self.lock:
            self._index()
            _check_stop(cancel)
            self.root.mkdir(mode=0o700, exist_ok=True)
            if payload is not None:
                if not 1 <= len(payload) <= MAX_BYTES:
                    raise ValueError("invalid expert payload size")
                path = self._shard_path("sha256:" + sha256_bytes(payload))
                if _revision(path):
                    if path.read_bytes() != payload:
                        raise ValueError("expert cache conflict")
                else:
                    with path.open("xb") as file:
                        file.write(payload)
                        file.flush()
                        os.fsync(file.fileno())
                    _sync_directory(self.root)
            body = dict(previous=self._tip, model=active["model_id"], checkpoint=active["checkpoint_id"], members=members,
                        dense=dense, before=before, scores=scores)
            entry = dict(body=body, signature=en.sign(load_identity(self.head.identity), DOMAIN, body))
            if en.signer(entry["signature"], DOMAIN, body) != self.head.agent:
                raise ValueError("local expert identity changed")
            _check_stop(cancel)
            if not self.path.exists():
                _durable_json(self.anchor, dict(count=0, digest=self.origin))
            _durable_json(self.path, [*self._history, entry])
            _durable_json(self.anchor, dict(count=len(self._history) + 1, digest=en.digest(entry)))
            self._revision = None
            self._selection(active)

    def carry(self, parent, candidate, stage, dense, cancel):
        """Requalify each shard and the routed result before changing the decoder."""
        snapshot = self._selection(parent)
        if not snapshot.members:
            return True
        prepared = self._selection(candidate)
        if prepared.members:
            return _improves(snapshot.scores, prepared.scores) and _improves(dense, prepared.scores)
        model, tokenizer = _decoder(candidate, stage)
        _, tests = self.head.material()
        members, weights = [], []
        for item, tensors in zip(snapshot.members, snapshot.tensors):
            score = _evaluate(model, tokenizer, tests, [tensors], cancel)
            if _improves(dense, score):
                members.append(dict(item, individual=score))
                weights.append(tensors)
        if members:
            combined = (members[0]["individual"] if len(members) == 1
                        else _evaluate(model, tokenizer, tests, weights, cancel))
            if not (_improves(dense, combined) and _improves(snapshot.scores, combined)):
                # A useful individual can survive a change of decoder even when its old mixture cannot.
                eligible = [m for m in members if _improves(snapshot.scores, m["individual"])]
                if not eligible:
                    return _improves(snapshot.scores, dense)
                members = [min(eligible, key=lambda m: (m["individual"], m["id"]))]
                combined = members[0]["individual"]
            # This record becomes visible only after the signed dense selection commits.
            self._save(candidate, members, dense, snapshot.scores, combined, cancel)
            return True
        return _improves(snapshot.scores, dense)

    def _consider(self, state, selected, model, tokenizer, tests, item, tensors, cancel):
        active = state["active"]
        payload = save(tensors)
        item["id"] = "sha256:" + sha256_bytes(payload)
        if any(m["id"] == item["id"] for m in selected.members):
            self.last = "Already using this expert."
            return False
        dense = _evaluate(model, tokenizer, tests, [], cancel)
        before = selected.scores or dense
        individual = _evaluate(model, tokenizer, tests, [tensors], cancel)
        if not _improves(dense, individual):
            self.last = "The expert did not improve local evaluation."
            return False
        item["individual"] = individual
        pairs = [(m, w) for m, w in zip(selected.members, selected.tensors)
                 if (m["agent"], m["slot"]) != (item["agent"], item["slot"])]
        if len(pairs) == experts.MAX_EXPERTS:
            # At capacity, incoming authors can still compete with the weakest peer slot.
            victim = max((m for m, _ in pairs if m["agent"] != self.head.agent),
                         key=lambda m: (m["individual"][0], m["id"]))
            pairs = [(m, w) for m, w in pairs if m != victim]
        pairs.append((item, tensors))
        pairs.sort(key=lambda pair: (pair[0]["agent"], pair[0]["slot"]))
        members, weights = map(list, zip(*pairs))
        combined = (individual if len(pairs) == 1 else _evaluate(model, tokenizer, tests, weights, cancel))
        if not (_improves(dense, combined) and _improves(before, combined)):
            # A stronger single expert may improve on the full roster.
            if not _improves(before, individual):
                self.last = "The routed mixture did not improve local evaluation."
                return False
            members, combined = [item], individual
        if self.head.read()["tip"] != state["tip"] or self._selection(active).revision != selected.revision:
            raise ValueError("the expert training parent changed")
        self._save(active, members, dense, before, combined, cancel, payload=payload)
        self.last = ("Local expert selected." if item["agent"] == self.head.agent
                     else "Peer expert selected after local evaluation.")
        return True

    def learn(self, reader, steps, cancel):
        """Specialize one local slot, keeping different rounds' experts separately addressable."""
        _check_stop(cancel)
        state = self.head.read()
        active = state["active"]
        selected = self._selection(active)
        data, tests = self.head.material()
        if reader is not None:
            data, _ = _checked_reader(reader, tests, self.head.root, self.head.agent)
        model, tokenizer = _decoder(active, Path(active["run"]))
        own = {m["slot"]: w for m, w in zip(selected.members, selected.tensors)
               if m["agent"] == self.head.agent}
        slot = next((i for i in range(LOCAL_SLOTS) if i not in own),
                    (active["generation"] + self._local_cursor) % LOCAL_SLOTS)
        self._local_cursor += 1
        seed = secrets.randbelow(2**31)
        weights = experts.train_expert(model, tokenizer, data, steps, seed, cancel, previous=own.get(slot))
        item = dict(agent=self.head.agent, slot=slot, dataset=data.manifest["dataset_id"])
        if not self._consider(state, selected, model, tokenizer, tests, item, weights, cancel):
            return None
        return weights, dict(seed=seed, steps=steps, num_threads=torch.get_num_threads(),
                             tokens=steps * experts.BATCH_SIZE * model.config.context_length,
                             provenance=_provenance(data), metrics=experts.losses(model, tokenizer, data, weights, cancel))

    def include(self, verified, cancel):
        """Called only with the result of the authenticated expert transfer verifier."""
        _check_stop(cancel)
        manifest, weights = verified
        agent, cid = manifest["agent_id"], manifest["contribution_id"]
        stamp = datetime.fromisoformat(manifest["created_utc"])
        now = datetime.now(timezone.utc)
        from .expert_exchange import address
        if (stamp.tzinfo is None or not -60 <= (now - stamp).total_seconds() <= 86400
                or not _id(agent) or agent == self.head.agent or not _id(cid)
                or manifest["parent_checkpoint_id"] != address(self.head.seed)
                or manifest["tokenizer_id"] != self.head.seed["tokenizer_id"]
                or not _id(manifest["dataset_id"]) or manifest["dataset_id"] in self.head.settings["evaluation"]):
            raise ValueError("ineligible peer expert")
        order = [stamp.timestamp(), cid]
        state = self.head.read()
        active = state["active"]
        selected = self._selection(active)
        if order <= self._newest.get(agent, []):
            self.last = "Skipped a previously considered peer revision."
            return False
        model, tokenizer = _decoder(active, Path(active["run"]))
        item = dict(agent=agent, slot=0, dataset=manifest["dataset_id"], order=order)
        return self._consider(state, selected, model, tokenizer, self.head.material()[1], item, weights, cancel)
