"""A local, self-verifying lineage. No remote identity can select this node's model."""
from __future__ import annotations

import json
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
from copy import deepcopy
from pathlib import Path

import torch

from . import catalog, enrollment as en
from .checkpoint import load_checkpoint, read_checkpoint_metadata, save_checkpoint
from .checkpoint_sync import _durable_json, _sync_directory, _verified_run
from .config import ModelConfig, TrainingConfig
from .dataset import PreparedDataset, load_prepared_dataset, sha256_bytes, split_documents
from .federation import MAX_SAMPLE_COUNT, _global_l2_norm, _validation_loss
from .generations import _id, model_identity
from .identity import agent_id_from_public_key, load_identity, public_key_bytes
from .learning_control import exclusive
from .model import VelveteenLM
from .pilot_head import _artifacts, _revision
from .tokenizer import ByteBPETokenizer
from .training import Trainer

DOMAIN = "velveteen-local-evolution-v1"
DISCOVERY_PROTOCOL = en.digest("velveteen-pglaf-book-v1")
MINIMUM = 1e-6
MAX_NORM = 10.0


def address(seed):
    """Only cumulative deltas relative to this canonical seed use this Holochain index."""
    return en.digest([DOMAIN, "seed-relative", seed["model_id"]])


def _check_stop(cancel):
    if cancel.is_set():
        raise InterruptedError("local learning stopped")


def _scores(model, tokenizer, holdouts, cancel):
    scores = []
    for data in holdouts:
        _check_stop(cancel)
        scores.append(_validation_loss(model, data, tokenizer, cancel=cancel))
    return scores


def _improves(before, after):
    return (len(before) == len(after) > 0
            and all(type(n) in (float, int) and math.isfinite(n) and n >= 0 for n in before + after)
            and before[0] - after[0] >= MINIMUM and all(x >= y for x, y in zip(before, after)))


def _provenance(data):
    """Public dataset fields of the existing signed contribution schema."""
    return dict(dataset_id=data.manifest["dataset_id"], dataset_manifest_hash=data.manifest_hash,
                dataset_source=data.manifest["source"], dataset_license=data.manifest["license"],
                sample_count=len(data.train_documents), validation_sample_count=len(data.validation_documents))


def _book_text(value, limit):
    return (isinstance(value, str) and value.isprintable() and bool(value.strip())
            and len(value.encode()) <= limit)


def _check_reader_evidence(body, evaluation):
    """Replay only the signed receipt. Never require old caches, a current catalog or a network."""
    key, dataset, provenance = body["reader"], body["dataset"], body["provenance"]
    if dataset in evaluation or provenance["dataset_id"] != dataset:
        raise ValueError("invalid signed reader provenance")
    if body["catalog"] == catalog.CATALOG_HASH:
        if "book" in body or key not in catalog.SPLITS or dataset != catalog.SPLITS[key]:
            raise ValueError("invalid signed reader provenance")
        return
    # Freeze this edition's limits independently of future discovery policies.
    book = body.get("book")
    if (body["catalog"] != DISCOVERY_PROTOCOL or not isinstance(book, dict)
            or set(book) != {"source_id", "title", "author", "dataset_id", "sha256", "bytes"}
            or not re.fullmatch(r"pg-book-[1-9][0-9]{0,5}", key)
            or key in {"pg-book-11", "pg-book-21", "pg-book-55", "pg-book-14668"}
            or book["source_id"] != key or not _id(dataset) or book["dataset_id"] != dataset
            or not _book_text(book["title"], 160) or book["title"] != provenance["dataset_source"]
            or not _book_text(book["author"], 240) or not _book_text(provenance["dataset_license"], 128)
            or not all(isinstance(digest, str) and _id("sha256:" + digest)
                       for digest in (book["sha256"], provenance["dataset_manifest_hash"]))
            or type(book["bytes"]) is not int or not 1 <= book["bytes"] <= 512 * 1024
            or any(type(n) is not int or not 1 <= n <= MAX_SAMPLE_COUNT
                   for n in (provenance["sample_count"], provenance["validation_sample_count"]))):
        raise ValueError("invalid signed book provenance")


def _checked_reader(reader, holdouts, root, agent):
    """Bind the in-memory paragraphs to a pinned split or a local acquisition before tokenization."""
    if (not isinstance(reader, PreparedDataset) or not isinstance(reader.manifest, dict)
            or reader.train_conversations is not None or reader.validation_conversations is not None):
        raise ValueError("expected a prepared plain-text reader")
    # PreparedDataset is frozen but contains mutable lists and a mutable manifest.
    data = deepcopy(reader)
    manifest = dict(data.manifest)
    dataset_id = manifest.pop("dataset_id", None)
    key = manifest.get("source_id")
    if not isinstance(key, str) or en.digest(manifest) != dataset_id:
        raise ValueError("reader differs from the approved catalog")
    evidence = dict(reader=key, catalog=catalog.CATALOG_HASH, dataset=dataset_id)
    if key not in catalog.SPLITS:
        if not key.startswith("pg-book-"):
            raise ValueError("reader differs from the approved catalog")
        from .book_discovery import admission
        from .language_data import DISCOVERY_LICENSE, discovery_id, discovery_url, reserved_book
        number = discovery_id(key)
        if (manifest.get("schema_version") != 2 or manifest.get("dataset_kind") != "language-pretraining"
                or manifest.get("language") != "en" or manifest.get("source_url") != discovery_url(number)
                or manifest.get("license") != DISCOVERY_LICENSE or not _book_text(manifest.get("source"), 160)
                or not _book_text(manifest.get("author"), 240) or reserved_book(manifest["source"], manifest["author"])):
            raise ValueError("invalid discovered book manifest")
        book = admission(root, data, agent)
        if book != dict(source_id=key, dataset_id=dataset_id, title=manifest["source"], author=manifest["author"],
                        sha256=manifest.get("raw_sha256"), bytes=manifest.get("raw_bytes")):
            raise ValueError("book differs from its acquisition")
        if any(book["sha256"] == h.manifest.get("raw_sha256", h.manifest.get("input_sha256")) for h in holdouts):
            raise ValueError("reader overlaps evaluation material")
        evidence.update(catalog=DISCOVERY_PROTOCOL, book=book)
    for split, documents in (("train", data.train_documents), ("validation", data.validation_documents)):
        if (not isinstance(documents, list) or not documents or len(documents) != manifest.get(f"{split}_documents")
                or not all(isinstance(doc, str) for doc in documents)
                or sha256_bytes(("\n\n".join(documents) + "\n").encode()) != manifest.get(f"{split}_sha256")
                or any(split_documents(doc) != [doc] for doc in documents)):
            raise ValueError("reader paragraphs differ from the approved split")
    train = set(data.train_documents)
    if (not train.isdisjoint(data.validation_documents)
            or any(dataset_id == h.manifest["dataset_id"] or not train.isdisjoint(h.validation_documents)
                   for h in holdouts)):
        raise ValueError("reader overlaps evaluation material")
    evidence["provenance"] = _provenance(data)
    _check_reader_evidence(evidence, [h.manifest["dataset_id"] for h in holdouts])
    return data, evidence


class Evolution:
    """A signed local history, anchored separately from the atomic active selection."""

    STORAGE_CHOICES = (2, 4, 8)

    def __init__(self, root, seed_run, identity, dataset, evaluation, *, storage_gib=2, experts=False):
        if type(storage_gib) is not int or storage_gib not in self.STORAGE_CHOICES:
            raise ValueError("choose a local storage limit of 2, 4 or 8 GiB")
        # A local resource preference must never change the signed lineage.
        self.storage_gib = storage_gib
        self.root = Path(root).expanduser().absolute()
        self.path = self.root / "active.json"
        self.anchor = self.root / "anchor.json"
        self.identity = Path(identity).expanduser()
        self.agent = agent_id_from_public_key(public_key_bytes(load_identity(self.identity)))
        self.seed_run = Path(seed_run).expanduser().resolve()
        self.seed = dict(model_identity(self.seed_run), generation=0)
        self.dataset = Path(dataset).expanduser()
        self.evaluation = [Path(p).expanduser() for p in evaluation]
        self._mutex = threading.Lock()
        self._revision = None
        self._resample = False
        train, tests = self.material()
        self.settings = dict(seed=self.seed, agent=self.agent, training=train.manifest["dataset_id"],
                             evaluation=[d.manifest["dataset_id"] for d in tests])
        self.origin = en.digest([DOMAIN, self.settings])
        if not self.root.exists():
            self.root.mkdir(parents=True, mode=0o700)
        if self.root.is_symlink() or not self.root.is_dir() or self.root.stat().st_mode & 0o077:
            raise ValueError("use a private evolution directory")
        with exclusive(self.root / "selection.lock", wait=True):
            if not os.path.lexists(self.path):
                if any(p.name != "selection.lock" for p in self.root.iterdir()):
                    raise ValueError("missing evolution history or nonempty destination")
                _durable_json(self.path, dict(settings=self.settings, history=[]))
                _durable_json(self.anchor, dict(count=0, digest=self.origin))
        self.read()
        self.experts = None
        if experts:
            from .expert_bank import ExpertBank
            self.experts = ExpertBank(self)

    def material(self):
        train = load_prepared_dataset(self.dataset)
        tests = [load_prepared_dataset(p) for p in self.evaluation]
        ids = [d.manifest["dataset_id"] for d in tests]
        if (not tests or len(set(ids)) != len(ids) or train.manifest["dataset_id"] in ids
                or any(d.train_conversations is not None for d in [train, *tests])):
            raise ValueError("use separate prepared plain-text training and evaluation datasets")
        seen = set(train.train_documents)
        for data in tests:
            if not seen.isdisjoint(data.validation_documents):
                raise ValueError("evaluation documents overlap training or another evaluation split")
            seen.update(data.validation_documents)
        if hasattr(self, "settings") and (train.manifest["dataset_id"] != self.settings["training"]
                                         or ids != self.settings["evaluation"]):
            raise ValueError("local learning material changed")
        return train, tests

    def _run(self, model):
        return self.seed_run if not model["generation"] else self.root / "models" / model["checkpoint_id"][7:]

    def _verify(self, model):
        run = self._run(model)
        if run.is_symlink() or _verified_run(run, model) != dict(model, run=str(run.resolve())):
            raise ValueError("local checkpoint does not match signed history")
        return dict(model, run=str(run.resolve()))

    def _replay(self, history, anchor):
        current, previous, tip = self.seed, None, self.origin
        watermarks = {}
        if (not isinstance(history, list) or type(anchor["count"]) is not int
                or not 0 <= anchor["count"] <= len(history)
                or not anchor["count"] and anchor["digest"] != tip):
            raise ValueError("local learning history was truncated")
        last_scores = None
        for index, event in enumerate(history, 1):
            body = event["body"]
            model, action = body["model"], body["action"]
            if (body["previous"] != tip or en.signer(event["signature"], DOMAIN, body) != self.agent
                    or body["from"] != current["model_id"] or not _id(model["checkpoint_id"])):
                raise ValueError("invalid local learning signature or parent")
            if action == "rollback":
                if model != previous:
                    raise ValueError("invalid local rollback")
                previous, last_scores = None, None
            else:
                before, after = body["before"], body["after"]
                if (action not in ("train", "merge") or model["generation"] != current["generation"] + 1
                        or model["parent_model_id"] != current["model_id"]
                        or model["weight_hash"] == current["weight_hash"]
                        or model["tokenizer_id"] != self.seed["tokenizer_id"]
                        or model["architecture"] != self.seed["architecture"]
                        or len(before) != len(self.evaluation) or not _improves(before, after)
                        or last_scores is not None and any(
                            not math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-7)
                            for x, y in zip(before, last_scores))):
                    raise ValueError("invalid local learning or retention evidence")
                if action == "merge":
                    agent, order = body["agent"], body["order"]
                    if (agent == self.agent or not _id(agent) or not _id(order[1])
                            or order <= watermarks.get(agent, []) or not _improves(before, body["individual"])):
                        raise ValueError("replayed or ineligible peer model")
                    watermarks[agent] = order
                elif "reader" in body or "book" in body:
                    _check_reader_evidence(body, self.settings["evaluation"])
                elif body["dataset"] != self.settings["training"]:
                    raise ValueError("local training differs from the pinned sample")
                previous, last_scores = current, after
            current, tip = model, en.digest(event)
            if index == anchor["count"] and tip != anchor["digest"]:
                raise ValueError("local history conflicts with its anchor")
        return current, previous, tip, watermarks

    def _read(self):
        revision = _revision(self.path), _revision(self.anchor)
        if revision == self._revision and self._artifacts == _artifacts(self._runs):
            return self._cached
        raw = json.loads(self.path.read_bytes())
        if raw["settings"] != self.settings:
            raise ValueError("seed, key or evaluation material differs from the original lineage")
        anchor = json.loads(self.anchor.read_bytes())
        history = raw["history"]
        current, previous, tip, consumed = self._replay(history, anchor)
        self._runs = tuple(dict.fromkeys((self.seed_run, self._run(current))))
        artifacts = _artifacts(self._runs)
        self._verify(self.seed)
        active = self._verify(current)
        if artifacts != _artifacts(self._runs) or revision != (_revision(self.path), _revision(self.anchor)):
            raise ValueError("local weights or history changed while verifying")
        if len(history) > anchor["count"]:
            _durable_json(self.anchor, dict(count=len(history), digest=tip))
        status = "rolled_back" if history and history[-1]["body"]["action"] == "rollback" else "evolving"
        self._cached = dict(active=active, previous=previous, history=history, pilot_status=status,
                            tip=tip, consumed=consumed)
        self._revision = revision[0], _revision(self.anchor)
        self._artifacts = artifacts
        return self._cached

    def read(self):
        try:
            with self._mutex, exclusive(self.root / "selection.lock", wait=True):
                return deepcopy(self._read())
        except (KeyError, AttributeError, IndexError, TypeError, OverflowError) as exc:
            raise ValueError("invalid local learning history") from exc

    def space_available(self):
        """Bound private checkpoint storage without deleting signed history or rollback models."""
        checkpoint, _ = read_checkpoint_metadata(self.seed_run)
        reserve = 8 * (checkpoint / "model.safetensors").stat().st_size + 8 * 1024**2
        if shutil.disk_usage(self.root).free < reserve + 512 * 1024**2:
            return False
        used = sum(p.lstat().st_size for p in self.root.rglob("*") if p.is_file())
        return used + reserve <= self.storage_gib * 1024**3

    def _commit(self, state, model, action, cancel, **evidence):
        with self._mutex, exclusive(self.root / "selection.lock", wait=True):
            checked = self._read()
            if checked["tip"] != state["tip"]:
                raise ValueError("local parent changed during evaluation")
            body = {"previous": checked["tip"], "from": checked["active"]["model_id"],
                    "action": action, "model": model, **evidence}
            event = dict(body=body, signature=en.sign(load_identity(self.identity), DOMAIN, body))
            history = [*checked["history"], event]
            self._replay(history, dict(count=len(checked["history"]), digest=checked["tip"]))
            self._verify(model)
            _check_stop(cancel)
            _durable_json(self.path, dict(settings=self.settings, history=history))
            return deepcopy(self._read()["active"])

    def rollback(self):
        from .learning_control import LearningControl
        with exclusive(LearningControl(self.path).owner):
            state = self.read()
            if state["previous"] is None:
                raise ValueError("no prior local generation available")
            return self._commit(state, state["previous"], "rollback", threading.Event())

    def _install(self, state, stage, action, before, after, cancel, **evidence):
        active = state["active"]
        model = dict(model_identity(stage, active["model_id"]), generation=active["generation"] + 1)
        if self.experts is not None and not self.experts.carry(active, model, stage, after, cancel):
            self._resample = True
            return None
        target = self._run(model)
        target.parent.mkdir(exist_ok=True, mode=0o700)
        if target.parent.is_symlink() or os.path.lexists(target):
            raise ValueError("refusing to overwrite an existing checkpoint")
        _check_stop(cancel)
        stage.rename(target)
        _sync_directory(target.parent)
        return self._commit(state, model, action, cancel, before=before, after=after, **evidence)

    def train(self, steps, threads, cancel, *, reader: PreparedDataset | None = None):
        """Continue AdamW and the sampler from the last local model, keeping the seed immutable."""
        _check_stop(cancel)
        if type(steps) is not int or type(threads) is not int or not 1 <= steps <= 100 or not 1 <= threads <= 4:
            raise ValueError("invalid local training budget")
        state = self.read()
        parent = state["active"]
        run = Path(parent["run"])
        data, holdouts = self.material()
        evidence = dict(dataset=data.manifest["dataset_id"])
        if reader is not None:
            data, evidence = _checked_reader(reader, holdouts, self.root, self.agent)
            _check_stop(cancel)
        tokenizer = ByteBPETokenizer.load(run / "tokenizer.json")
        model = VelveteenLM(ModelConfig.from_dict(parent["architecture"]))
        _, metadata = read_checkpoint_metadata(run)
        total = metadata["step"] + steps
        cfg = TrainingConfig(steps=total, num_threads=threads, seed=secrets.randbits(32),
                             eval_interval=total, checkpoint_interval=total)
        with tempfile.TemporaryDirectory(dir=self.root) as scratch:
            stage = Path(scratch) / "candidate"
            trainer = Trainer(model=model, dataset=data, tokenizer=tokenizer, run_dir=stage, training_config=cfg)
            tokenizer.save(stage / "tokenizer.json")
            loaded = load_checkpoint(run, model, trainer.optimizer, None if self._resample else trainer.generator,
                                     tokenizer.tokenizer_id)
            if loaded["checkpoint_id"] != parent["checkpoint_id"]:
                raise ValueError("training parent changed")
            if parent["generation"] == 0 and not self._resample:
                # Fork the restored seed sampler once so peers with identical data
                # don't all repeat the same windows. Children resume their own stream.
                torch.rand(1 + int(self.agent[-4:], 16), generator=trainer.generator)
            trainer.global_step = metadata["step"]
            trainer.parent_checkpoint_ids = [parent["checkpoint_id"]]
            trainer.cumulative_tokens_processed = int(metadata["metrics"].get("tokens_processed_total") or 0)
            if metadata["dataset_id"] == data.manifest["dataset_id"] and (run / "training-progress.json").is_file():
                shutil.copyfile(run / "training-progress.json", stage / "training-progress.json")
                trainer._restore_document_progress(metadata)
            before = _scores(model, tokenizer, holdouts, cancel)
            original = {k: v.clone() for k, v in model.state_dict().items()}
            result = trainer.run(cancel=cancel)
            norm = _global_l2_norm({k: v - original[k] for k, v in model.state_dict().items()})
            after = _scores(model, tokenizer, holdouts, cancel)
            self._resample = not math.isfinite(norm) or norm > MAX_NORM or not _improves(before, after)
            if self._resample:
                return None
            return self._install(state, stage, "train", before, after, cancel, steps=steps, norm=norm,
                                 tokens=result["tokens_processed"], **evidence)

    def merge(self, item, order, cancel):
        """Evaluate the received model and its equal blend independently on local holdouts."""
        _check_stop(cancel)
        state = self.read()
        parent = state["active"]
        agent = item.manifest["agent_id"]
        if (agent == self.agent or order[1] != item.manifest["contribution_id"]
                or order <= state["consumed"].get(agent, [])
                or item.manifest["parent_checkpoint_id"] != address(self.seed)
                or item.manifest["dataset_id"] in self.settings["evaluation"]):
            raise ValueError("ineligible or already incorporated peer model")
        _, tests = self.material()
        run = Path(parent["run"])
        tokenizer = ByteBPETokenizer.load(run / "tokenizer.json")
        model = VelveteenLM(ModelConfig.from_dict(parent["architecture"]))
        load_checkpoint(self.seed_run, model, expected_tokenizer_id=tokenizer.tokenizer_id)
        remote = {k: v.double() + item.updates[k].double() for k, v in model.state_dict().items()}
        optimizer, generator = torch.optim.AdamW(model.parameters()), torch.Generator()
        metadata = load_checkpoint(run, model, optimizer, generator, tokenizer.tokenizer_id)
        if metadata["checkpoint_id"] != parent["checkpoint_id"]:
            raise ValueError("merge parent changed")
        before = _scores(model, tokenizer, tests, cancel)
        change = {k: remote[k] - v.double() for k, v in model.state_dict().items()}
        if _global_l2_norm(change) > MAX_NORM:
            return None
        blended = {k: (v.double() + change[k] * .5).float() for k, v in model.state_dict().items()}
        model.load_state_dict(remote)
        individual = _scores(model, tokenizer, tests, cancel)
        if not _improves(before, individual):
            return None
        model.load_state_dict(blended)
        after = _scores(model, tokenizer, tests, cancel)
        if not _improves(before, after):
            return None
        with tempfile.TemporaryDirectory(dir=self.root) as scratch:
            stage = Path(scratch) / "candidate"
            tokenizer.save(stage / "tokenizer.json")
            ref = en.digest([DOMAIN, parent["model_id"], order[1]])
            save_checkpoint(stage, model, optimizer, generator, metadata["step"], model.config,
                            dict(method="equal-model-blend", contribution_id=order[1]),
                            tokenizer.tokenizer_id, ref, ref[7:],
                            dict(tokens_processed_total=metadata["metrics"].get("tokens_processed_total", 0)),
                            [parent["checkpoint_id"]])
            return self._install(state, stage, "merge", before, after, cancel, agent=agent, order=order,
                                 individual=individual, source=item.manifest["local_checkpoint_id"])
