"""Bounded checkpoint pulls over the authenticated Holochain signal channel."""
from __future__ import annotations

import base64
import collections
import fcntl
import heapq
from hashlib import sha256
import json
import os
import queue
import re
import secrets
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from safetensors import SafetensorError

from .checkpoint import file_sha256, read_checkpoint_metadata
from .dataset import canonical_json, sha256_bytes
from .generations import ActiveModelRegistry, _id, model_identity, signing_record
from .synchronization import IDENTITY_FIELDS, SyncPolicy, LineagePoll

CHUNK_BYTES = 256 * 1024
MAX_BYTES = 128 * 1024 * 1024
FILES = ("metadata.json", "model.safetensors", "optimizer.safetensors", "runtime.safetensors", "tokenizer.json")
HEX = re.compile(r"[0-9a-f]{64}")
REQUEST_ID = re.compile(r"[0-9a-f]{32}")


class CheckpointStorageFull(ValueError):
    """Local retention budget cannot accommodate this verified inventory."""


def _durable_json(path: Path, data: Any) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(canonical_json(data) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _sync_directory(path.parent)


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _verified_run(run: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    _, metadata = read_checkpoint_metadata(run)
    if metadata["model_config"] != manifest["architecture"] or metadata["tokenizer_id"] != manifest["tokenizer_id"]:
        raise ValueError("checkpoint architecture or tokenizer differs from the signed generation")
    try:
        identity = model_identity(run, manifest["parent_model_id"])
    except SafetensorError as exc:
        raise ValueError("invalid checkpoint Safetensors data") from exc
    if any(identity[key] != manifest[key] for key in (*IDENTITY_FIELDS, "model_id")):
        raise ValueError("checkpoint weights do not match the approved generation")
    return {**identity, "run": str(run.resolve()), "generation": manifest["generation"],
            **({"education": manifest["education"]} if "education" in manifest else {})}


def _inventory(files: dict[str, Any], limit: int) -> int:
    if not isinstance(files, dict) or set(files) != set(FILES):
        raise ValueError("invalid checkpoint inventory file list")
    total = 0
    for name in FILES:
        descriptor = files[name]
        if not isinstance(descriptor, dict) or set(descriptor) != {"size", "chunks", "sha256"}:
            raise ValueError("invalid checkpoint file descriptor")
        size = descriptor["size"]
        if type(size) is not int or not 1 <= size <= limit:
            raise ValueError("invalid checkpoint file size")
        if name.endswith(".json") and size > 1024 * 1024:
            raise ValueError("checkpoint JSON exceeds 1 MiB")
        chunks = descriptor["chunks"]
        if (not isinstance(chunks, list) or len(chunks) != (size + CHUNK_BYTES - 1) // CHUNK_BYTES
                or not all(HEX.fullmatch(digest) for digest in chunks)
                or not HEX.fullmatch(descriptor["sha256"])):
            raise ValueError("invalid checkpoint inventory hashes")
        total += size
    if total > limit:
        raise ValueError("checkpoint exceeds the configured transfer size limit")
    return total


class CheckpointSync:
    def __init__(
        self, registry: ActiveModelRegistry, policy: SyncPolicy, directory: Path, *,
        provide: bool = True, max_bytes: int = MAX_BYTES, storage_bytes: int = 512 * 1024 * 1024,
        retention: int = 3, bytes_per_second: int = 2 * 1024 * 1024,
        upload_workers: int = 1, timeout: float = 10,
        learner_root: Path | None = None,
    ) -> None:
        if not (CHUNK_BYTES <= max_bytes <= MAX_BYTES and max_bytes <= storage_bytes <= 8 * MAX_BYTES
                and 1 <= upload_workers <= 4 and 2 <= retention <= 16 and CHUNK_BYTES <= bytes_per_second <= 64 * CHUNK_BYTES):
            raise ValueError("invalid checkpoint synchronization limits")
        self.registry = registry
        self.policy = policy
        self.poll = LineagePoll(policy)
        self.provider_rotation = 0
        self.directory = directory.resolve()
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.registry.path.parent.mkdir(parents=True, exist_ok=True)
        self.provide = provide
        self.limit = max_bytes
        self.storage = storage_bytes
        self.retention = retention
        self.rate = bytes_per_second
        self.upload_workers = upload_workers
        self.timeout = timeout
        self.learner_root = learner_root
        self.pending: dict[str, tuple[str, str, str, queue.Queue[str]]] = {}
        self.guard = threading.Lock()
        self.requests: queue.Queue[tuple[str, dict[str, str]]] = queue.Queue(8)
        self.providers: dict[str, dict[str, Any]] = {}
        self.authorized: set[str] = set()
        self.served: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()
        self.participant_role = "model consumer"
        self.available_providers: list[str] = []
        self.last_sync: float | None = None
        self.last_sync_model: str | None = None
        self.sync_seconds: float | None = None
        self.transferred_bytes: int | None = None
        try:
            last = json.loads(self.registry.path.with_suffix(".sync-status.json").read_text())
            self.last_sync = last.get("last_successful_sync")
            self.last_sync_model = last.get("last_sync_model_id")
            self.sync_seconds = last.get("duration_seconds")
            self.transferred_bytes = last.get("transferred_bytes")
        except (OSError, ValueError):
            pass

    def _status(self, status: str, **fields: Any) -> None:
        _durable_json(self.registry.path.with_suffix(".sync-status.json"), {
            "status": status, "at": time.time(), "participant_role": self.participant_role, "serves_checkpoints": self.provide,
            "last_successful_sync": self.last_sync, "last_sync_model_id": self.last_sync_model,
            "duration_seconds": self.sync_seconds,
            "transferred_bytes": self.transferred_bytes, "available_providers": self.available_providers,
            "storage_bytes": self._usage(), **fields,
        })

    def status_error(self, exc: Exception) -> None:
        self._status("error", message=str(exc)[:300], needs_attention=isinstance(exc, (ValueError, PermissionError)))

    def _usage(self) -> int:
        return sum(path.stat().st_size for path in self.directory.rglob("*") if path.is_file())

    def _permitted(self, sender: str, target: str, kind: str, payload: str) -> bool:
        return sender in self.authorized

    def _available(self, sender: str, target: str, kind: str, payload: str) -> dict | None:
        return self.served.get(target)

    def handle(self, event: dict[str, Any]) -> None:
        try:
            sender, message = event["from_agent"], event["message"]
            request, target, kind, payload = (message[key] for key in ("request_id", "model_id", "kind", "payload"))
            if not REQUEST_ID.fullmatch(request) or not _id(target) or not isinstance(payload, str):
                return
            if kind in {"inventory_response", "chunk_response"}:
                with self.guard:
                    pending = self.pending.get(request)
                    if pending and pending[:3] == (sender, target, kind) and len(payload) <= (
                        128 * 1024 if kind == "inventory_response" else 350 * 1024
                    ):
                        pending[3].put_nowait(payload)
            elif (self.provide and kind in {"inventory", "chunk_request"} and len(payload) <= 256
                  and self._permitted(sender, target, kind, payload)):
                self.requests.put_nowait((sender, message))
        except (KeyError, TypeError, queue.Full):
            return

    def start_provider(self, client: Any, stop: threading.Event) -> list[threading.Thread]:
        rate_lock = threading.Lock()
        next_slot = 0.0

        def serve() -> None:
            nonlocal next_slot
            while not stop.is_set():
                try:
                    sender, message = self.requests.get(timeout=0.25)
                except queue.Empty:
                    continue
                try:
                    target = message["model_id"]
                    available = self._available(sender, target, message["kind"], message["payload"])
                    payload = ""
                    if available is not None:
                        if message["kind"] == "inventory":
                            payload = canonical_json(available["inventory"]).decode()
                        else:
                            name, index = json.loads(message["payload"])
                            if name not in available["paths"] or type(index) is not int:
                                raise ValueError("invalid checkpoint chunk request")
                            entry = available["inventory"][name]
                            if not 0 <= index < len(entry["chunks"]):
                                raise ValueError("checkpoint chunk index out of bounds")
                            with available["paths"][name].open("rb") as stream:
                                stream.seek(index * CHUNK_BYTES)
                                data = stream.read(CHUNK_BYTES)
                            if sha256_bytes(data) == entry["chunks"][index]:
                                payload = base64.b64encode(data).decode()
                            with rate_lock:
                                now = time.monotonic()
                                next_slot = max(next_slot, now) + len(data) / self.rate
                                delay = next_slot - now
                            if stop.wait(delay):
                                return
                    self._send(client, sender, target, message["request_id"], message["kind"].replace(
                        "chunk_request", "chunk"
                    ) + "_response", payload)
                except (KeyError, ValueError, TypeError, OSError, RuntimeError):
                    continue

        workers = [threading.Thread(target=serve, name=f"velveteen-checkpoint-provider-{index}", daemon=True)
                   for index in range(self.upload_workers)]
        for worker in workers:
            worker.start()
        return workers

    @staticmethod
    def _send(client: Any, peer: str, target: str, request: str, kind: str, payload: str) -> None:
        client.call("checkpoint-message", remote_agent_pubkey=peer,
                    message={"request_id": request, "model_id": target, "kind": kind, "payload": payload})

    def _pull(self, client: Any, peer: str, target: str, kind: str, payload: str = "") -> str:
        request = secrets.token_hex(16)
        response: queue.Queue[str] = queue.Queue(1)
        with self.guard:
            self.pending[request] = (peer, target, ("chunk" if kind == "chunk_request" else kind) + "_response", response)
        try:
            self._send(client, peer, target, request, kind, payload)
            try:
                return response.get(timeout=self.timeout)
            except queue.Empty as exc:
                raise TimeoutError("checkpoint provider response timed out") from exc
        finally:
            with self.guard:
                self.pending.pop(request)

    def update_peers(self, profiles: dict[str, dict[str, Any]], own_agent: str, signing_id: str | None = None) -> None:
        if signing_id in self.policy.members:
            self.participant_role = "authorized validator and training contributor" if self.learner_root else "authorized validator"
        elif self.provide:
            self.participant_role = "checkpoint provider"
        self.authorized = {row["holochain_agent_pubkey"] for row in profiles.values()} - {own_agent}
        others = ((agent, row) for agent, row in profiles.items() if row["holochain_agent_pubkey"] != own_agent)
        # Validators are likely to have independently built copies. Replicas may also serve.
        if self.policy.education and "legacy" in self.policy.education:
            salt = f"{own_agent}:{self.provider_rotation}".encode()
            self.providers = dict(heapq.nsmallest(16, others, key=lambda row: (
                row[0] not in self.policy.members, sha256(salt + row[0].encode()).digest())))
            self.provider_rotation += 1
        else:
            self.providers = dict(sorted(others, key=lambda row: (row[0] not in self.policy.members, row[0]))[:16])

    def _advertise(self, run: Path, manifest: dict[str, Any]) -> None:
        if not self.provide or manifest["model_id"] in self.served:
            return
        _verified_run(run, manifest)
        checkpoint, _ = read_checkpoint_metadata(run)
        paths = {name: (run if name == "tokenizer.json" else checkpoint) / name for name in FILES}
        if sum(path.stat().st_size for path in paths.values()) > self.limit:
            return
        files = {}
        for name, path in paths.items():
            chunks = []
            whole = sha256()
            with path.open("rb") as stream:
                for data in iter(lambda: stream.read(CHUNK_BYTES), b""):
                    chunks.append(sha256_bytes(data))
                    whole.update(data)
            files[name] = {"size": path.stat().st_size, "sha256": whole.hexdigest(), "chunks": chunks}
        _inventory(files, self.limit)
        self.served[manifest["model_id"]] = {"inventory": files, "paths": paths}
        while len(self.served) > self.retention:
            self.served.popitem(last=False)

    def _receive(self, client: Any, peer: str, manifest: dict[str, Any], files: dict[str, Any]) -> tuple[Path, int]:
        target = manifest["model_id"]
        total = _inventory(files, self.limit)
        start = time.monotonic()
        received = 0
        # Identical artifact manifests share progress even across providers. Different
        # providers can legitimately serialize the same weights into different checkpoints.
        digest = sha256_bytes(canonical_json(files))
        staging = self.directory / f".partial-{target[7:]}-{digest}"
        final = self.directory / (target[7:] + "-" + digest)
        if final.exists():
            try:
                _verified_run(final, manifest)
            except (OSError, ValueError, RuntimeError, KeyError):
                final.rename(self.directory / ("corrupt-" + secrets.token_hex(8)))
            else:
                return final, 0
        existing = sum(path.stat().st_size for path in staging.iterdir()) if staging.is_dir() else 0
        for alternate in sorted(self.directory.glob(f".partial-{target[7:]}-*"), key=lambda path: path.stat().st_mtime):
            if self._usage() + total - existing <= self.storage:
                break
            if (alternate != staging and not alternate.is_symlink() and alternate.is_dir()
                    and HEX.fullmatch(alternate.name.rsplit("-", 1)[-1])):
                shutil.rmtree(alternate)
        if self._usage() + total - existing > self.storage:
            raise CheckpointStorageFull("checkpoint cache is at its storage limit")
        staging.mkdir(mode=0o700, exist_ok=True)
        complete = 0
        for name in FILES:
            entry = files[name]
            path = staging / name
            with path.open("r+b" if path.exists() else "w+b") as stream:
                for index, digest_hex in enumerate(entry["chunks"]):
                    offset = index * CHUNK_BYTES
                    length = min(CHUNK_BYTES, entry["size"] - offset)
                    stream.seek(offset)
                    data = stream.read(length)
                    if len(data) != length or sha256_bytes(data) != digest_hex:
                        encoded = self._pull(client, peer, target, "chunk_request", json.dumps([name, index]))
                        data = base64.b64decode(encoded, validate=True)
                        if len(data) != length or sha256_bytes(data) != digest_hex:
                            raise ValueError("checkpoint chunk integrity check failed")
                        stream.seek(offset)
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                        received += length
                        time.sleep(max(0, received / self.rate - (time.monotonic() - start)))
                    complete += length
                    self._status("downloading", latest_generation=manifest["generation"], model_id=target,
                                 received_bytes=complete, total_bytes=total, provider=peer)
                stream.truncate(entry["size"])
                stream.flush()
                os.fsync(stream.fileno())
            if file_sha256(path) != entry["sha256"]:
                raise ValueError("checkpoint file integrity check failed")
        try:
            _verified_run(staging, manifest)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError):
            shutil.rmtree(staging)
            raise
        _sync_directory(staging)
        staging.rename(final)
        self.sync_seconds = round(time.monotonic() - start, 3)
        _sync_directory(self.directory)
        return final, received

    def tick(self, client: Any) -> dict[str, Any] | None:
        with self.registry.path.with_suffix(".sync.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return self._tick(client)

    def _tick(self, client: Any) -> dict[str, Any] | None:
        cache = self.directory / "verified-lineage.json"
        try:
            known = json.loads(cache.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            known = []
        try:
            state = self.registry.read()
        except (FileNotFoundError, json.JSONDecodeError):
            state = None
        if state is not None:
            if SyncPolicy.from_registry(state) != self.policy:
                raise ValueError("registry trust policy differs from the pinned policy")
            history = [{"manifest": event["manifest"], "approvals": event["approvals"]}
                       for event in state["history"] if event["action"] in {"activate", "synchronize"}]
            # Imported history contains metadata for skipped generations as well.
            overlap = min(len(history), len(known))
            if any(history[i]["manifest"] != known[i]["manifest"] for i in range(overlap)):
                raise ValueError("local registry conflicts with the pinned verified history")
            if len(history) > len(known):
                known = history
            if state["history"] and state["history"][-1].get("reason") == "user_requested":
                active = state["active"]
                anchor = self.policy.verify_chain(history[:active["generation"]])
                if _verified_run(Path(active["run"]), anchor) != active:
                    raise ValueError("the selected rollback checkpoint failed verification")
                self._status("paused", message="Local rollback is selected.")
                return active
        chain = self.poll.discover(client, known)
        if chain != known or not cache.exists():
            _durable_json(cache, chain)
        if not chain:
            self._status("waiting", latest_generation=0)
            if state is None:
                return None
            active = state["active"]
            if _verified_run(Path(active["run"]), self.policy.seed) != active:
                raise ValueError("the local seed checkpoint differs from the pinned policy")
            return active

        latest = chain[-1]["manifest"]
        target = latest["model_id"]
        active = state["active"] if state is not None else None
        if active and active["model_id"] == target:
            try:
                verified = _verified_run(Path(active["run"]), latest)
                if verified != active:
                    raise ValueError("active checkpoint differs from its registry record")
                for event in state["history"][-self.retention:]:
                    record = event["model"]
                    if event.get("manifest") and "run" in record:
                        try:
                            self._advertise(Path(record["run"]), event["manifest"])
                        except (OSError, ValueError, RuntimeError, KeyError):
                            continue
                self._status("current", latest_generation=latest["generation"], model_id=target,
                             available_providers=self.available_providers)
                return active
            except (OSError, ValueError, RuntimeError, KeyError):
                self.served.pop(target, None)

        # Independently reconstructed candidates retain their local artifact IDs.
        if self.learner_root and active and latest["parent_model_id"] == active["model_id"]:
            candidate = self.learner_root / active["model_id"][7:] / "candidate"
            if candidate.exists() and not (self.learner_root / active["model_id"][7:] / "rejected").exists():
                try:
                    _verified_run(candidate, latest)
                    # Preserve the autonomous learner's activation event and live
                    # inference behavior while allowing later offline catch-up.
                    selected = self.registry.activate(candidate, latest, chain[-1]["approvals"])
                except (OSError, ValueError, RuntimeError, KeyError):
                    pass
                else:
                    self._advertise(candidate, latest)
                    self._status("current", latest_generation=latest["generation"], model_id=target)
                    return selected
        self._status("discovering_providers", latest_generation=latest["generation"], model_id=target)
        self._prune(state, target)
        for directory in sorted(self.directory.glob(target[7:] + "-*")):
            try:
                _verified_run(directory, latest)
            except (OSError, ValueError, RuntimeError, KeyError):
                continue
            return self._install(directory, chain, active, 0)
        providers: list[str] = []
        self.available_providers = providers
        inventories = []
        failure = None
        for agent, row in self.providers.items():
            peer = row["holochain_agent_pubkey"]
            try:
                payload = self._pull(client, peer, target, "inventory")
                if not payload:
                    continue
                files = json.loads(payload)
                _inventory(files, self.limit)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                failure = exc
                continue
            providers.append(agent)
            digest = sha256_bytes(canonical_json(files))
            partial = self.directory / f".partial-{target[7:]}-{digest}"
            saved = sum(path.stat().st_size for path in partial.iterdir()) if partial.is_dir() else 0
            inventories.append((saved, peer, files))
            # Prefer a checkpoint that can resume without changing its artifact
            # identity. Keep other inventories for fallback if the download fails.
            if saved or not any(self.directory.glob(f".partial-{target[7:]}-*")):
                try:
                    directory, received = self._receive(client, peer, latest, files)
                except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                    failure = exc
                    inventories.pop()
                    continue
                return self._install(directory, chain, active, received, providers)
        for _, peer, files in sorted(inventories, key=lambda item: -item[0]):
            try:
                directory, received = self._receive(client, peer, latest, files)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
                failure = exc
                continue
            return self._install(directory, chain, active, received, providers)
        self._status("provider_unavailable", latest_generation=latest["generation"], model_id=target,
                     available_providers=providers, message=("No reachable provider supplied a verified checkpoint."
                     + (f" Last error: {str(failure)[:180]}" if failure else "")))
        return None

    def _install(self, directory: Path, chain: list[dict[str, Any]], active: dict[str, Any] | None,
                 received: int, providers: list[str] | None = None) -> dict[str, Any]:
        installed = self.registry.install_verified(directory, self.policy, chain, active)
        self._advertise(directory, chain[-1]["manifest"])
        self.last_sync = time.time()
        self.last_sync_model = installed["model_id"]
        self.transferred_bytes = received
        self._status("synchronized", latest_generation=installed["generation"], model_id=installed["model_id"],
                     transferred_bytes=received, available_providers=providers or [])
        return installed

    def _prune(self, state: dict[str, Any] | None, target: str) -> None:
        state = state or {"history": []}
        protected = {target}
        for entry in [state.get("active"), state.get("previous")]:
            if entry:
                protected.add(entry["model_id"])
        for event in state["history"][-self.retention:]:
            protected.add(event["model"]["model_id"])
        for path in self.directory.iterdir():
            if re.fullmatch(r"corrupt-[0-9a-f]{16}", path.name) and not path.is_symlink() and path.is_dir():
                shutil.rmtree(path)
                continue
            match = re.fullmatch(r"(?:\.partial-)?([0-9a-f]{64})-[0-9a-f]{64}", path.name)
            if match and "sha256:" + match[1] not in protected and not path.is_symlink() and path.is_dir():
                self.served.pop("sha256:" + match[1], None)
                shutil.rmtree(path)


def contribute_current(client: Any, registry: ActiveModelRegistry, policy: SyncPolicy, identity: Path,
                       dataset: Path, output: Path, shared: Path, steps: int) -> dict[str, Any]:
    """Publish one registered non-voting participant's update against its approved base."""
    from .config import TrainingConfig
    from .dataset import load_prepared_dataset
    from .federation import create_contribution
    from .peer_transport import peer_registration_status, publish_contribution_bundle

    if policy.education or registry.path.with_suffix(".learner.json").is_file():
        raise ValueError("use the enrolled dashboard learner for this registry")
    profile = peer_registration_status(identity_path=identity, holochain=client)
    if profile["status"] != "connected":
        raise ValueError("register this signing identity with the conductor first")
    if profile["agent_id"] in policy.members:
        raise ValueError("validators must publish through the autonomous learner")
    if load_prepared_dataset(dataset).manifest["dataset_id"] in policy.evaluation_datasets:
        raise ValueError("use training data separate from the held-out evaluation datasets")

    def current() -> dict[str, Any]:
        state = registry.read()
        if SyncPolicy.from_registry(state) != policy:
            raise ValueError("registry differs from the pinned trust policy")
        known = [{"manifest": item["manifest"], "approvals": item["approvals"]}
                 for item in state["history"] if item["action"] in {"activate", "synchronize"}]
        chain = policy.discover(client, known)
        if not chain or chain[-1]["manifest"]["model_id"] != state["active"]["model_id"]:
            raise ValueError("synchronize the latest approved generation before publishing")
        active = state["active"]
        if _verified_run(Path(active["run"]), chain[-1]["manifest"]) != active:
            raise ValueError("local checkpoint differs from the authorized model")
        return active

    active = current()
    run = Path(active["run"])
    parent = active["model_id"]
    saved = signing_record(identity, parent, "submission") if policy.rounds else None
    if saved:
        from .peer_transport import _bundle_manifest
        if not output.is_dir() or _bundle_manifest(output, verify_delta=True)["contribution_id"] != saved:
            raise ValueError("this identity has a signed update for this parent; retry with the original output directory")
        cid = saved
    else:
        contribution = create_contribution(
            base_run=run, dataset_dir=dataset, identity_path=identity, output_dir=output,
            network_parent_id=parent, agent_name="Velveteen contributor",
            training_config=TrainingConfig(steps=steps, num_threads=1, batch_size=2, eval_batches=1),
            training_deadline=time.monotonic() + 300,
        )
        cid = contribution["contribution_id"]
    # Serialize local activation with this last parent check and publication.
    with registry.lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        if current() != active:
            raise ValueError("the approved model changed while the contribution trained")
        if policy.rounds:
            signing_record(identity, parent, "submission", cid)
        return publish_contribution_bundle(bundle_dir=output, base_run=run, identity_path=identity,
                                           share_dir=shared, holochain=client, network_parent_id=parent,
                                           max_update_norm=policy.rounds.max_update_norm if policy.rounds else 10.0)
