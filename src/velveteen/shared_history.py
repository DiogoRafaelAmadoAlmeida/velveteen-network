"""Portable, parent-linked decoder revisions. No owner, placements or private keys in genesis.

This journal checks signed claims and deterministic growth. The receiving
pipeline must independently score the actual shards before selecting a tip.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import stat
import zlib
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock

from . import enrollment as en
from .checkpoint_sync import _sync_directory
from .config import ModelConfig
from .dataset import canonical_json
from .evolution import _book_text, _check_reader_evidence
from .federation import MAX_SAMPLE_COUNT
from .generations import _id
from .identity import agent_id_from_public_key, public_key_bytes
from .language_data import DISCOVERY_LICENSE, reserved_book
from .model_parallel import _model_id
from .parallel_layers import MAX_HEADER_BYTES, shared_identity_block, weight_bytes
from .parallel_worker import MAX_PACKET, checked_config, content

DOMAIN = "velveteen-shared-decoder-history-v1"
MAX_RECORD = 512 * 1024
MAX_PAGE_RECORDS = 64
PACKED_PAGE_RECORDS = 192
MAX_JOURNAL = 512 * 1024**2
MAX_RETRY_BYTES = 32 * 1024**2
MAX_RETRY_RECORDS = 16384
LOSS_TOLERANCE = 1e-5
MIN_IMPROVEMENT = 1e-6


def unpack_page(payload: bytes) -> list[bytes]:
    """Decode exactly one bounded stream. Never decompress an unchecked tail."""
    if not payload or len(payload) > MAX_RECORD:
        raise ValueError("invalid history page size")
    decoder = zlib.decompressobj()
    try:
        raw = decoder.decompress(payload, MAX_RECORD + 1)
    except zlib.error as exc:
        raise ValueError("invalid compressed history") from exc
    if len(raw) > MAX_RECORD or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("invalid compressed history length")
    records = raw.split(b"\n", PACKED_PAGE_RECORDS)
    if len(records) > PACKED_PAGE_RECORDS or not all(records):
        raise ValueError("invalid history page")
    return records


def rank(tip: str, body: dict) -> tuple:
    """Smaller wins. Apply only after independently checking the candidate's score."""
    loss = body["loss"]
    return (-body["generation"], math.inf if loss is None else loss, -body["config"]["n_layers"], tip)


def _number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _provenance(item, evaluation):
    fields = {"dataset", "evaluation", "start", "provenance"}
    if not isinstance(item, dict) or set(item) not in (
            fields, fields | {"reader", "catalog"}, fields | {"reader", "catalog", "book"}):
        raise ValueError("invalid training provenance")
    data = item["provenance"]
    if (item["evaluation"] != evaluation or item["dataset"] == evaluation or not _id(item["dataset"])
            or type(item["start"]) is not int or not 0 <= item["start"] < 2**63
            or not isinstance(data, dict) or set(data) != {
                "dataset_id", "dataset_manifest_hash", "dataset_source", "dataset_license",
                "sample_count", "validation_sample_count"}
            or data["dataset_id"] != item["dataset"] or not isinstance(data["dataset_manifest_hash"], str)
            or not _id("sha256:" + data["dataset_manifest_hash"])
            or any(not _book_text(data[k], 1024) for k in ("dataset_source", "dataset_license"))
            or any(type(data[k]) is not int or not 1 <= data[k] <= MAX_SAMPLE_COUNT
                   for k in ("sample_count", "validation_sample_count"))):
        raise ValueError("invalid source or evaluation evidence")
    if "reader" in item:
        _check_reader_evidence(item, [evaluation])
        if "book" in item and (data["dataset_license"] != DISCOVERY_LICENSE
                               or reserved_book(item["book"]["title"], item["book"]["author"])):
            raise ValueError("invalid discovered book evidence")
    elif any(re.search(r"\b(private|confidential|chats?|conversations?)\b", data[k], re.I)
             for k in ("dataset_source", "dataset_license")):
        raise ValueError("prepared source must be public plain text")


def _training(evidence, evaluation, context):
    if (not isinstance(evidence, dict)
            or set(evidence) != {"accepted", "before", "after", "loss", "lr", "tokens", "provenance"}
            or evidence["accepted"] is not True
            or not all(_number(evidence[k]) for k in ("before", "after", "loss", "lr"))
            or not 0 < evidence["lr"] <= 1
            or type(evidence["tokens"]) is not int or evidence["tokens"] != context
            or evidence["before"] - evidence["after"] < MIN_IMPROVEMENT):
        raise ValueError("invalid training scores or budget")
    _provenance(evidence["provenance"], evaluation)


@lru_cache(maxsize=512)
def _identity_digest(config, stage, seed):
    # Cache only digests. Even replay of a very deep model allocates one block at a time.
    return content(shared_identity_block(config, stage, seed))


def _transition(parent, body):
    if body["action"] == "train":
        before = body["evidence"]["before"]
        previous_loss = parent["loss"]
        if (body["generation"] != parent["generation"] + 1 or body["config"] != parent["config"]
                or body["digests"] == parent["digests"]
                or previous_loss is not None and (abs(before - previous_loss) > LOSS_TOLERANCE
                                                  or body["loss"] >= previous_loss)):
            raise ValueError("training does not continue the parent revision")
    else:
        config = checked_config(body["config"])
        start = len(parent["digests"])
        extra = body["evidence"]["layers_added"]
        if (body["generation"] != parent["generation"] or body["loss"] != parent["loss"]
                or body["growth_peak"] != parent["growth_peak"] + extra
                or body["digests"][:start] != parent["digests"]):
            raise ValueError("growth must preserve all existing layers, scores and generations")
        for stage in range(start, config.n_layers + 1):
            if body["digests"][stage] != _identity_digest(config, stage, body["evidence"]["seed"]):
                raise ValueError("growth did not append the deterministic identity block")


class Journal:
    """Immutable content-addressed records. Selection and physical placement are separate."""

    def __init__(self, root: Path, config: ModelConfig, tokenizer_id: str, digests: list[str],
                 evaluation: str, *, max_bytes: int = MAX_JOURNAL):
        self.config = checked_config(config.to_dict())
        if (not _id(tokenizer_id) or not _id(evaluation) or len(digests) != config.n_layers + 1
                or not all(map(_id, digests)) or type(max_bytes) is not int or max_bytes < 1
                or max(weight_bytes(config, i) for i in (0, 1)) + MAX_HEADER_BYTES > MAX_PACKET):
            raise ValueError("invalid shared decoder seed or storage limit")
        self.tokenizer_id, self.evaluation = tokenizer_id, evaluation
        model = _model_id(config, tokenizer_id, digests)
        self._initial = dict(version=DOMAIN, action="initialize", previous=None, evidence={}, author=None,
                             generation=0, growth_peak=1, config=config.to_dict(), tokenizer_id=tokenizer_id,
                             digests=list(digests), model_id=model, loss=None, evaluation=evaluation,
                             source={"seed_model": model})
        raw = canonical_json(dict(body=self._initial, signature=None))
        self.genesis = content(raw)
        self.root = Path(root) / "records"
        if self.root.parent.is_symlink() or self.root.is_symlink():
            raise ValueError("unsafe shared history directory")
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self._used = sum(path.lstat().st_size for path in self.root.glob("*.json"))
        self._lock = Lock()
        self._anchored = deque([self.genesis], maxlen=32)
        self._retry = OrderedDict()
        self._retry_bytes = 0
        with self._lock:
            self._store_locked(self.genesis, raw)

    def _path(self, tip):
        if not _id(tip) or self.root.parent.is_symlink() or self.root.is_symlink():
            raise ValueError("invalid history address")
        return self.root / (tip[7:] + ".json")

    def _bytes(self, tip):
        path = self._path(tip)
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_RECORD:
            raise ValueError("invalid history file")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            raw = stream.read(MAX_RECORD + 1)
        if len(raw) != info.st_size or content(raw) != tip:
            raise ValueError("history record hash mismatch")
        return raw

    def _store_locked(self, tip, raw):
        path = self._path(tip)
        if os.path.lexists(path):
            if self._bytes(tip) != raw:
                raise ValueError("existing history record differs")
            return
        if len(raw) > MAX_RECORD or self._used + len(raw) > self.max_bytes:
            raise ValueError("shared history storage limit reached")
        with NamedTemporaryFile(dir=self.root) as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
            try:
                os.link(out.name, path)
            except FileExistsError:
                if self._bytes(tip) != raw:
                    raise ValueError("concurrent history conflict")
            self._used += len(raw)
        _sync_directory(self.root)

    def _decode(self, tip, raw):
        if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_RECORD or content(raw) != tip:
            raise ValueError("invalid history record size or hash")
        try:
            event = json.loads(raw)
            if (not isinstance(event, dict) or set(event) != {"body", "signature"}
                    or canonical_json(event) != raw):
                raise ValueError("noncanonical history record")
            body = event["body"]
            if tip == self.genesis:
                return body
            if (not isinstance(body, dict) or body.keys() != self._initial.keys()
                    or body["version"] != DOMAIN or body["source"] != self._initial["source"]
                    or body["tokenizer_id"] != self.tokenizer_id or body["evaluation"] != self.evaluation
                    or not _id(body["previous"]) or body["action"] not in ("train", "grow")
                    or en.signer(event["signature"], DOMAIN, body) != body["author"]):
                raise ValueError("invalid signed history record or lineage")
            cfg = checked_config(body["config"])
            if (canonical_json(body["config"]) != canonical_json(replace(self.config, n_layers=cfg.n_layers).to_dict())
                    or cfg.n_layers < self.config.n_layers
                    or type(body["generation"]) is not int or not 0 <= body["generation"] < 2**63
                    or type(body["growth_peak"]) is not int
                    or body["growth_peak"] != 1 + cfg.n_layers - self.config.n_layers
                    or not isinstance(body["digests"], list) or len(body["digests"]) != cfg.n_layers + 1
                    or not all(map(_id, body["digests"]))
                    or body["model_id"] != _model_id(cfg, self.tokenizer_id, body["digests"])
                    or (body["generation"] == 0) != (body["loss"] is None)
                    or (body["loss"] is not None and not _number(body["loss"]))):
                raise ValueError("invalid shared model description")
            evidence = body["evidence"]
            if body["action"] == "train":
                _training(evidence, self.evaluation, cfg.context_length)
                if body["loss"] != evidence["after"]:
                    raise ValueError("history loss does not match the candidate evaluation")
            elif (not isinstance(evidence, dict) or set(evidence) != {"layers_added", "seed"}
                    or type(evidence["layers_added"]) is not int or not 1 <= evidence["layers_added"] <= 32
                    or type(evidence["seed"]) is not int or evidence["seed"] != int(body["previous"][7:23], 16)):
                raise ValueError("invalid growth evidence")
            return body
        except (TypeError, KeyError, AttributeError, RecursionError, OverflowError) as error:
            raise ValueError("malformed history record") from error

    def raw(self, tip: str) -> bytes:
        """Serve one exact record, including the original author's signature."""
        raw = self._bytes(tip)
        self._decode(tip, raw)
        return raw

    def page(self, tip: str, stop: str, *, packed=False) -> bytes:
        """Return a bounded suffix of canonical, newline-free records, newest first."""
        records, size = [], 0
        while len(records) < (PACKED_PAGE_RECORDS if packed else MAX_PAGE_RECORDS):
            try:
                raw = self._bytes(tip)
                if size + len(raw) > MAX_RECORD:
                    break
                body = self._decode(tip, raw)
            except (OSError, ValueError):
                if not records:
                    raise
                break  # Another holder may have the rest of the history.
            records.append(raw)
            size += len(raw) + 1
            tip = body["previous"]
            if tip in (None, self.genesis, stop):
                break
        raw = b"\n".join(records)
        return zlib.compress(raw, 1) if packed else raw

    def read(self, tip: str) -> dict:
        """Check one record. Use verify before restoring a tip from disk."""
        return self._decode(tip, self._bytes(tip))

    def verify(self, tip: str) -> dict:
        """Replay the entire branch iteratively, retaining only the tip and adjacent records."""
        result = child = self.read(tip)
        while child["previous"] is not None:
            parent = self.read(child["previous"])
            _transition(parent, child)
            child = parent
        with self._lock:
            self._anchored.append(tip)
        return result

    def _parent(self, tip):
        # A previously authenticated prefix needs no second full replay for every
        # new gradient step. Never trust a disk marker or remote summary for this.
        with self._lock:
            known = tip in self._anchored
        return self.read(tip) if known else self.verify(tip)

    def append(self, previous: str, state: dict, action: str, key, **evidence) -> tuple[str, dict]:
        parent = self._parent(previous)
        if (state.get("tokenizer_id", self.tokenizer_id) != self.tokenizer_id
                or state.get("evaluation", self.evaluation) != self.evaluation):
            raise ValueError("shared decoder lineage mismatch")
        config = checked_config(state["config"])
        body = dict(version=DOMAIN, previous=previous, action=action, evidence=evidence,
                    author=agent_id_from_public_key(public_key_bytes(key)), source=self._initial["source"],
                    tokenizer_id=self.tokenizer_id, evaluation=self.evaluation, config=state["config"],
                    digests=state["digests"], generation=state["generation"], growth_peak=state["growth_peak"],
                    model_id=_model_id(config, self.tokenizer_id, state["digests"]),
                    loss=evidence.get("after") if action == "train" else parent["loss"])
        raw = canonical_json(dict(body=body, signature=en.sign(key, DOMAIN, body)))
        tip = content(raw)
        checked = self._decode(tip, raw)
        _transition(parent, checked)
        with self._lock:
            self._store_locked(tip, raw)
            self._anchored.append(tip)
        return tip, checked

    def _remember_interruption(self, staged, pending):
        """Cache signed bytes only after a failed fetch. They are never journal entries."""
        limit = min(MAX_RETRY_BYTES, self.max_bytes)
        remaining = limit
        for record in pending[:MAX_RETRY_RECORDS]:
            raw = (staged / record[7:]).read_bytes()
            remaining -= len(raw)
            if remaining < 0:
                break
            with self._lock:
                if record in self._retry:
                    self._retry.move_to_end(record)
                    continue
                while len(self._retry) >= MAX_RETRY_RECORDS or self._retry_bytes + len(raw) > limit:
                    self._retry_bytes -= len(self._retry.popitem(last=False)[1])
                self._retry[record] = raw
                self._retry_bytes += len(raw)

    def sync(self, tip: str, fetch: Callable[[str], bytes], *, resumable=False) -> dict:
        """Fetch missing records newest-first, then validate from a known prefix.

        Temporary files bound RAM independently of branch length. Never let a
        dangling suffix, failed signature or truncated reply select any model.
        """
        cursor = tip
        if os.path.lexists(self._path(cursor)):
            return self._parent(cursor)
        reserved = 0
        try:
            with TemporaryDirectory(dir=self.root) as directory:
                staged = Path(directory)
                pending = []
                while not os.path.lexists(self._path(cursor)):
                    # Inbound requests must be able to read our records while we
                    # wait on another participant, even during simultaneous sync.
                    raw = None
                    if resumable:
                        with self._lock:
                            raw = self._retry.pop(cursor, None)
                            if raw is not None:
                                self._retry_bytes -= len(raw)
                    if raw is None:
                        try:
                            raw = fetch(cursor)
                        except (OSError, RuntimeError, ValueError):
                            if resumable:
                                self._remember_interruption(staged, pending)
                            raise
                    # A retry saves a round trip only. Check the content address,
                    # signature and lineage again, then replay from a known parent.
                    body = self._decode(cursor, raw)
                    with self._lock:
                        if os.path.lexists(self._path(cursor)):
                            break
                        if self._used + len(raw) > self.max_bytes:
                            raise ValueError("shared history storage limit reached")
                        reserved += len(raw)
                        self._used += len(raw)
                    (staged / cursor[7:]).write_bytes(raw)
                    pending.append(cursor)
                    cursor = body["previous"]
                parent = self._parent(cursor)
                for record in reversed(pending):
                    path = staged / record[7:]
                    raw = path.read_bytes()
                    body = self._decode(record, raw)
                    _transition(parent, body)
                    with self._lock:
                        path.unlink()
                        self._used -= len(raw)
                        reserved -= len(raw)
                        self._store_locked(record, raw)
                    parent = body
                with self._lock:
                    self._anchored.append(tip)
                return parent
        finally:
            with self._lock:
                self._used -= reserved
