"""Read a prepared pilot registry without granting its writer authority over trust."""
from __future__ import annotations

import fcntl
import json
import os
import stat
import threading
from copy import deepcopy
from pathlib import Path

from cryptography.exceptions import InvalidSignature

from .checkpoint import resolve_checkpoint
from .checkpoint_sync import FILES, _durable_json, _verified_run
from .dataset import canonical_json, sha256_bytes
from .generations import ActiveModelRegistry, _id
from .synchronization import IDENTITY_FIELDS, SyncPolicy


def _digest(value):
    return "sha256:" + sha256_bytes(canonical_json(value))


def _revision(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("pilot inputs must be regular files")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _artifacts(runs):
    revisions = []
    for run in runs:
        if not run.is_absolute() or run.is_symlink():
            raise ValueError("pilot checkpoint must use a real absolute run directory")
        revisions.append(_revision(run / "latest.json"))
        checkpoint = resolve_checkpoint(run)
        revisions.extend(_revision((run if name == "tokenizer.json" else checkpoint) / name) for name in FILES)
    return revisions


def _identity(record):
    return {key: record[key] for key in (*IDENTITY_FIELDS, "model_id", "generation")}


def _replay(state, policy, seed):
    if (type(state["version"]) is not int or state.get("schema", 2) != 2 or "education_policy" in state
            or SyncPolicy.from_registry(state) != policy or state["seed"] not in (seed, policy.seed)
            or not isinstance(state["history"], list)):
        raise ValueError("pilot registry differs from its pinned policy or seed")
    history = state["history"]
    certificates = [e for e in history if e["action"] in {"activate", "synchronize"}]
    policy.verify_chain(certificates)
    models, selected = [seed], seed
    for event in history:
        action, model = event["action"], event["model"]
        generation = model["generation"]
        if type(generation) is not int:
            raise ValueError("invalid pilot generation")
        if action in {"activate", "synchronize"}:
            manifest = event["manifest"]
            signed = _identity(manifest)
            if "run" in model or "checkpoint_id" in model or action == "activate":
                if not Path(model["run"]).is_absolute() or not _id(model["checkpoint_id"]):
                    raise ValueError("invalid pilot checkpoint reference")
                signed.update(run=model["run"], checkpoint_id=model["checkpoint_id"])
            if (event["from"] != manifest["parent_model_id"] or canonical_json(model) != canonical_json(signed)
                    or action == "activate" and event["from"] != selected["model_id"]):
                raise ValueError("pilot history differs from the signed generation")
            models.append(model)
        elif action == "rollback":
            if (set(event) != {"action", "reason", "from", "model"}
                    or event["reason"] not in {"user_requested", "corrupt_checkpoint"}
                    or event["from"] != selected["model_id"] or not 0 <= generation < selected["generation"]
                    or canonical_json(model) != canonical_json(models[generation])):
                raise ValueError("rollback must select an earlier verified pilot generation")
        else:
            raise ValueError("unknown pilot history event")
        selected = model
    if canonical_json(selected) != canonical_json(state["active"]):
        raise ValueError("pilot selection differs from the verified history")
    previous = state.get("previous")
    if previous is not None:
        generation = previous["generation"]
        if (type(generation) is not int or not 0 <= generation < len(models)
                or _identity(previous) != _identity(models[generation])):
            raise ValueError("previous pilot selection is outside verified history")
    height = selected["generation"]
    status = "rolled_back" if height < len(certificates) else "approved" if height else "seed"
    return status, certificates[height - 1]["manifest"] if height else seed


def _anchor(seed, policy, registered, history, previous):
    """Commit to all signed decisions and local rollbacks, independent of cache paths."""
    seed_hash = digest = _digest(seed)
    pin = _digest(policy.export()) if policy else None
    if previous is not None:
        count = previous["events"]
        if (previous["version"] != 1 or previous["seed"] != digest or previous["policy"] not in (None, pin)
                or previous["registered"] and not registered or type(count) is not int or not 0 <= count <= len(history)
                or count == 0 and previous["digest"] != digest):
            raise ValueError("pilot trust changed or verified history was truncated")
    for index, event in enumerate(history, 1):
        digest = _digest([digest, {**event, "model": event["model"]["model_id"]}])
        if previous is not None and index == count and digest != previous["digest"]:
            raise ValueError("pilot history conflicts with previously verified decisions")
    return {"version": 1, "seed": seed_hash, "policy": pin, "registered": registered,
            "events": len(history), "digest": digest}


class PilotHead:
    """Verify on revision change. Publication may already hold the registry's shared lock."""

    def __init__(self, root: Path, seed_run: Path):
        self.root, self.seed_run = root.expanduser().absolute(), seed_run.expanduser().resolve()
        self._registry = ActiveModelRegistry(self.root / "active.json")
        self.path, self.lock_path = self._registry.path, self._registry.lock_path
        self._seed = self.root / "seed.json"
        self._policy = self.root / "policy.json"
        self._pin = self.root / "policy.sha256"
        self._anchor = self.root / "head-anchor.json"
        self._mutex = threading.Lock()
        self._revision = None

    def read(self):
        return deepcopy(self._snapshot()[0])

    @property
    def policy(self) -> SyncPolicy | None:
        return deepcopy(self._snapshot()[1])

    def _snapshot(self):
        try:
            with self._mutex:
                if self.root.is_symlink():
                    raise ValueError("pilot root must be a real directory")
                lock = os.open(self.root / "head-anchor.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
                try:
                    info = os.fstat(lock)
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        raise ValueError("pilot history requires its own lock file")
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    return self._locked_snapshot(lock)
                finally:
                    os.close(lock)
        except (InvalidSignature, OSError, KeyError, TypeError, IndexError, AttributeError,
                RuntimeError, OverflowError) as exc:
            raise ValueError("pilot inputs or checkpoint failed verification") from exc

    def _inputs(self):
        return tuple(_revision(path) for path in (self._seed, self._policy, self._pin, self.path, self._anchor))

    def _read_policy(self, seed):
        if not self._policy.exists() and not self._pin.exists():
            return None
        if not self._policy.exists() or not self._pin.exists():
            raise ValueError("pilot trust policy or its fingerprint is missing")
        if self._policy.stat().st_size > 32768 or self._pin.stat().st_size > 128:
            raise ValueError("pilot trust files exceed their size limits")
        raw = json.loads(self._policy.read_bytes())
        if raw["schema"] != 2:
            raise ValueError("pilot following requires a schema 2 round policy")
        policy = SyncPolicy.parse(raw)
        if (canonical_json(raw) != canonical_json(policy.export()) or policy.seed != _identity(seed)
                or self._pin.read_text(encoding="ascii").strip() != _digest(policy.export())):
            raise ValueError("pilot policy does not match the operator pin and seed")
        return policy

    def _locked_snapshot(self, lock):
        revision = self._inputs()
        if revision == self._revision and self._artifacts == _artifacts(self._runs):
            return self._cached
        previous = json.loads(self._anchor.read_bytes()) if revision[-1] is not None else None
        if previous is None and (os.fstat(lock).st_size or self._revision is not None):
            raise ValueError("previously verified pilot history anchor is missing")

        pinned = json.loads(self._seed.read_bytes())
        seed = {**pinned, "run": str(self.seed_run)}
        if (type(seed["generation"]) is not int or seed["generation"] != 0
                or seed["parent_model_id"] is not None or "run" in pinned):
            raise ValueError("invalid pilot seed identity")
        policy = self._read_policy(seed)
        registered = revision[-2] is not None
        if registered:
            if policy is None:
                raise ValueError("a pilot registry requires a pinned policy")
            state = self._registry.read()
            status, approval = _replay(state, policy, seed)
        else:
            state = {"active": seed, "history": []}
            status = "seed" if policy else "waiting_for_policy"
            approval = seed
        anchor = _anchor(pinned, policy, registered, state["history"], previous)
        active = state["active"]
        runs = tuple(dict.fromkeys((self.seed_run, Path(active["run"]))))
        artifacts = _artifacts(runs)
        if canonical_json(_verified_run(self.seed_run, pinned)) != canonical_json(seed):
            raise ValueError("prepared pilot seed differs from the local checkpoint")
        if active != seed and _verified_run(Path(active["run"]), approval) != active:
            raise ValueError("selected checkpoint differs from its verified pilot generation")
        if revision != self._inputs() or artifacts != _artifacts(runs):
            raise ValueError("pilot inputs changed during verification")

        if previous != anchor:
            temporary = self._anchor.with_suffix(".tmp")
            if _revision(temporary) and temporary.lstat().st_nlink != 1:
                raise ValueError("pilot history staging path must be a private regular file")
            _durable_json(self._anchor, anchor)
        if not os.fstat(lock).st_size:
            # Detect loss of the anchor across restarts without writing to the registry.
            os.write(lock, b"1")
            os.fsync(lock)
        self._revision = (*revision[:-1], _revision(self._anchor))
        self._artifacts, self._runs = artifacts, runs
        self._cached = ({**state, "pilot_status": status}, policy)
        return self._cached
