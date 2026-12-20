from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import math
import os
import shutil
import stat
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import torch
from cryptography.exceptions import InvalidSignature

from .checkpoint import load_checkpoint, read_checkpoint_metadata
from .config import ModelConfig
from .dataset import canonical_json, sha256_bytes
from .federation import (
    CONTRIBUTION_SCHEMA,
    MAX_CONTRIBUTION_BYTES,
    MAX_MANIFEST_BYTES,
    load_and_verify_contribution,
)
from .holochain_bridge import HolochainClient
from .identity import agent_id_from_public_key, load_identity, public_key_bytes, verify_signature
from .model import VelveteenLM
from .tokenizer import ByteBPETokenizer

def _shared_storage_limit() -> int:
    """Local operator preference. The publisher and serving peer must agree."""
    setting = os.environ.get("VELVETEEN_SHARED_STORAGE_MIB", "512")
    if setting not in {"512", "2048"}:
        raise ValueError("VELVETEEN_SHARED_STORAGE_MIB must be 512 or 2048")
    return int(setting) * 1024**2


PEER_SCHEMA = 2
PROFILE_LIFETIME_SECONDS = 86_400
MAX_PROFILE_FUTURE_SECONDS = 86_400
MAX_PEER_PROFILES = 10_000
MAX_SHARED_BUNDLES = 2_000
MAX_SHARED_BYTES = _shared_storage_limit()
MAX_INCOMING_BUNDLES = 2_000
MAX_INCOMING_BYTES = 512 * 1024 * 1024
MAX_DOWNLOADS_PER_SYNC = 10
MAX_ACTIVE_TRANSFER_COUNT = 10
TRANSFER_CHUNK_BYTES = 256 * 1024
TRANSFER_ACK_WAIT_SECONDS = 15
TRANSFER_ACK_RETRY_COUNT = 3
PROFILE_SIGNATURE_DOMAIN = b"velveteen-peer-profile-v2\n"


def _is_sha256_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 71
        and value.startswith("sha256:")
        and all(char in "0123456789abcdef" for char in value[7:])
    )


def _is_hex(value: object, size: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == size
        and all(char in "0123456789abcdef" for char in value)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bundle_manifest(bundle_dir: Path, *, verify_delta: bool) -> dict[str, Any]:
    root = bundle_dir.expanduser()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"contribution bundle must be a real directory: {root}")
    if {entry.name for entry in root.iterdir()} != {"manifest.json", "update.safetensors"}:
        raise ValueError("contribution bundle must contain exactly a manifest and Safetensors update")
    manifest_path = root / "manifest.json"
    update_path = root / "update.safetensors"
    for path, maximum in ((manifest_path, MAX_MANIFEST_BYTES), (update_path, MAX_CONTRIBUTION_BYTES)):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size < 1 or info.st_size > maximum:
            raise ValueError(f"contribution file {path.name} has an invalid type or size")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("contribution manifest is not valid UTF-8 JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != CONTRIBUTION_SCHEMA:
        raise ValueError("unsupported contribution bundle schema")
    if manifest.get("kind") != "velveteen-model-delta":
        raise ValueError("unsupported contribution bundle kind")
    if not _is_sha256_id(manifest.get("agent_id")) or not _is_sha256_id(manifest.get("contribution_id")):
        raise ValueError("contribution agent or content identifier is malformed")
    public_key_hex = manifest.get("public_key")
    signature_hex = manifest.get("signature")
    if not _is_hex(public_key_hex, 64) or not _is_hex(signature_hex, 128):
        raise ValueError("contribution key or signature is malformed")
    try:
        public_key = bytes.fromhex(public_key_hex)
        signature = bytes.fromhex(signature_hex)
    except ValueError as exc:
        raise ValueError("contribution key or signature is not valid hexadecimal") from exc
    if agent_id_from_public_key(public_key) != manifest["agent_id"]:
        raise ValueError("contribution identity does not match its public key")
    if not _is_hex(manifest.get("delta_sha256"), 64):
        raise ValueError("contribution update hash is malformed")
    if manifest.get("delta_bytes") != update_path.stat().st_size:
        raise ValueError("contribution update size does not match its manifest")
    if verify_delta and _file_sha256(update_path) != manifest["delta_sha256"]:
        raise ValueError("contribution update hash does not match its manifest")

    unsigned = {key: value for key, value in manifest.items() if key not in {"signature", "contribution_id"}}
    try:
        verify_signature(public_key, signature, canonical_json(unsigned))
    except InvalidSignature as exc:
        raise ValueError("contribution signature verification failed") from exc
    expected_id = "sha256:" + sha256_bytes(canonical_json({"manifest": unsigned, "signature": signature_hex}))
    if manifest["contribution_id"] != expected_id:
        raise ValueError("contribution content identifier does not match its signed manifest")
    return manifest


def _verified_profile_record(record: dict[str, Any]) -> dict[str, Any] | None:
    profile = record.get("profile")
    author = record.get("holochain_agent_pubkey")
    if not isinstance(profile, dict) or not isinstance(author, str):
        return None
    agent_id = profile.get("agent_id")
    public_hex = profile.get("signing_public_key")
    expires = profile.get("expires_at_unix_seconds")
    proof_hex = profile.get("signing_proof")
    claimed_author = profile.get("holochain_agent_pubkey")
    if (profile.get("schema_version") != PEER_SCHEMA
            or not _is_sha256_id(agent_id)
            or not _is_hex(public_hex, 64)
            or claimed_author != author
            or not isinstance(proof_hex, str)
            or not _is_hex(proof_hex, 128)
            or isinstance(expires, bool)
            or not isinstance(expires, int)):
        return None
    try:
        public_key = bytes.fromhex(public_hex)
        if agent_id_from_public_key(public_key) != agent_id:
            return None
        unsigned = {key: value for key, value in profile.items() if key != "signing_proof"}
        verify_signature(
            public_key,
            bytes.fromhex(proof_hex),
            PROFILE_SIGNATURE_DOMAIN + canonical_json(unsigned),
        )
    except (ValueError, TypeError, InvalidSignature):
        return None
    return {
        "agent_id": agent_id,
        "signing_public_key": public_hex,
        "expires_at_unix_seconds": expires,
        "holochain_agent_pubkey": author,
        "action_hash": record.get("action_hash"),
    }


def _profile_map(records: list[dict[str, Any]], *, now: int | None = None) -> dict[str, dict[str, Any]]:
    current_time = int(time.time()) if now is None else now
    if len(records) > MAX_PEER_PROFILES:
        raise ValueError(f"Holochain peer profile list exceeds {MAX_PEER_PROFILES} records")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        verified = _verified_profile_record(record)
        if verified is None:
            continue
        expires = verified["expires_at_unix_seconds"]
        if not current_time < expires <= current_time + MAX_PROFILE_FUTURE_SECONDS:
            continue
        grouped.setdefault(verified["agent_id"], []).append(verified)

    result: dict[str, dict[str, Any]] = {}
    for agent_id, candidates in grouped.items():
        authors = {item["holochain_agent_pubkey"] for item in candidates}
        public_keys = {item["signing_public_key"] for item in candidates}
        if len(authors) != 1 or len(public_keys) != 1:
            # Conflicting Holochain authors for one Ed25519 ID are ambiguous and cannot authenticate peers.
            continue
        result[agent_id] = max(candidates, key=lambda item: item["expires_at_unix_seconds"])
    return result


@contextmanager
def shared_lease(root: Path, *, exclusive: bool = False):
    """Pin peer paths across processes. Rotation defers while any sender is using them."""
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(descriptor, (fcntl.LOCK_EX | fcntl.LOCK_NB) if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        os.close(descriptor)


def history_reader_online(history: Path) -> bool:
    """Only an upgraded local peer holds this lease for its whole lifetime."""
    try:
        with shared_lease(history, exclusive=True):
            return False
    except BlockingIOError:
        return True


class PeerBundleStore:
    def __init__(self, shared_dir: str | Path) -> None:
        self.root = Path(shared_dir).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink() or not self.root.is_dir():
            raise ValueError("peer shared path must be a real directory")
        self._lock = threading.Lock()
        self._register_lock = threading.Lock()
        self._bundles: dict[str, Path] = {}
        self._bundle_stats: dict[str, tuple[int, ...]] = {}
        self.refresh()

    @staticmethod
    def _folder_name(contribution_id: str) -> str:
        if not _is_sha256_id(contribution_id):
            raise ValueError("invalid contribution identifier")
        return contribution_id[7:]

    def register(self, bundle_dir: str | Path) -> dict[str, Any]:
        with self._register_lock:
            return self._register_locked(bundle_dir)

    def _register_locked(self, bundle_dir: str | Path) -> dict[str, Any]:
        source = Path(bundle_dir).expanduser()
        manifest = _bundle_manifest(source, verify_delta=True)
        target = self.root / self._folder_name(manifest["contribution_id"])
        if target.exists() or target.is_symlink():
            existing = _bundle_manifest(target, verify_delta=True)
            if existing["contribution_id"] != manifest["contribution_id"]:
                raise ValueError("shared bundle path already contains different content")
        else:
            self.refresh()
            with self._lock:
                current_count, current_bytes = self._shared_count, self._shared_bytes
            if current_count >= MAX_SHARED_BUNDLES:
                raise ValueError(f"peer shared directory is limited to {MAX_SHARED_BUNDLES} bundles")
            incoming_bytes = (source / "manifest.json").stat().st_size + (source / "update.safetensors").stat().st_size
            if current_bytes + incoming_bytes > MAX_SHARED_BYTES:
                raise ValueError(f"peer shared updates exceed the {MAX_SHARED_BYTES}-byte storage limit")
            staging = Path(tempfile.mkdtemp(prefix=".incoming-", dir=self.root))
            try:
                shutil.copyfile(source / "manifest.json", staging / "manifest.json")
                shutil.copyfile(source / "update.safetensors", staging / "update.safetensors")
                copied = _bundle_manifest(staging, verify_delta=True)
                if copied["contribution_id"] != manifest["contribution_id"]:
                    raise ValueError("copied contribution did not retain its content ID")
                os.rename(staging, target)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
        with self._lock:
            self._bundles[manifest["contribution_id"]] = target
        self.refresh()
        return manifest

    @staticmethod
    def _stat_signature(path: Path) -> tuple[int, ...]:
        directory = path.lstat()
        if not stat.S_ISDIR(directory.st_mode):
            raise ValueError("shared bundle path must be a real directory")
        manifest = (path / "manifest.json").lstat()
        update = (path / "update.safetensors").lstat()
        if (not stat.S_ISREG(manifest.st_mode) or not stat.S_ISREG(update.st_mode)
                or not 1 <= manifest.st_size <= MAX_MANIFEST_BYTES
                or not 1 <= update.st_size <= MAX_CONTRIBUTION_BYTES):
            raise ValueError("shared bundle files have invalid types or sizes")
        return (
            directory.st_dev, directory.st_ino, directory.st_mtime_ns,
            manifest.st_ino, manifest.st_mtime_ns, manifest.st_ctime_ns, manifest.st_size,
            update.st_ino, update.st_mtime_ns, update.st_ctime_ns, update.st_size,
            manifest.st_size + update.st_size,
        )

    def refresh(self) -> None:
        found: dict[str, Path] = {}
        found_stats: dict[str, tuple[int, ...]] = {}
        entries = list(self.root.iterdir())
        bundle_entries = [
            path for path in entries
            if len(path.name) == 64 and all(char in "0123456789abcdef" for char in path.name)
        ]
        if len(bundle_entries) > MAX_SHARED_BUNDLES:
            raise ValueError(f"peer shared directory exceeds {MAX_SHARED_BUNDLES} bundles")
        with self._lock:
            previous = dict(self._bundles)
            previous_stats = dict(self._bundle_stats)
        total_bytes = 0
        for path in entries:
            try:
                if path.is_symlink() or not path.is_dir():
                    continue
                if not all(char in "0123456789abcdef" for char in path.name) or len(path.name) != 64:
                    continue
                contribution_id = "sha256:" + path.name
                signature = self._stat_signature(path)
                total_bytes += signature[-1]
                if previous.get(contribution_id) == path and previous_stats.get(contribution_id) == signature:
                    found[contribution_id] = path
                    found_stats[contribution_id] = signature
                    continue
                manifest = _bundle_manifest(path, verify_delta=True)
                if manifest["contribution_id"] != contribution_id:
                    continue
                found[contribution_id] = path
                found_stats[contribution_id] = signature
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                print(f"Skipping invalid shared bundle {path.name}: {exc}", flush=True)
        if total_bytes > MAX_SHARED_BYTES:
            raise ValueError(f"peer shared updates exceed the {MAX_SHARED_BYTES}-byte storage limit")
        with self._lock:
            self._bundles = found
            self._bundle_stats = found_stats
            self._shared_count = len(bundle_entries)
            self._shared_bytes = total_bytes

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            paths = list(self._bundles.items())
        result = []
        for contribution_id, path in paths:
            try:
                manifest = _bundle_manifest(path, verify_delta=False)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            result.append({
                "contribution_id": contribution_id,
                "agent_id": manifest["agent_id"],
                "parent_checkpoint_id": manifest["parent_checkpoint_id"],
                "delta_bytes": manifest["delta_bytes"],
                "created_utc": manifest["created_utc"],
            })
        return result

    def get(self, contribution_id: str) -> Path | None:
        if not _is_sha256_id(contribution_id) or self.root.is_symlink():
            return None
        with self._lock:
            bundle = self._bundles.get(contribution_id)
            signature = self._bundle_stats.get(contribution_id)
        if bundle is not None:
            try:
                if self._stat_signature(bundle) == signature:
                    return bundle
            except (OSError, ValueError):
                pass
        if bundle is not None or (self.root / contribution_id[7:]).is_dir():
            # A different process may have registered or rotated the bundle between polls.
            self.refresh()
            with self._lock:
                bundle = self._bundles.get(contribution_id)
            if bundle is not None:
                return bundle

        # Older DHT records remain discoverable. Verify one exact retained copy on
        # demand, without adding history to the active index or its size budget.
        history = self.root / ".pilot-history"
        archived = history / contribution_id[7:]
        if history.is_symlink() or not history.is_dir():
            return None
        try:
            manifest = _bundle_manifest(archived, verify_delta=True)
        except (OSError, ValueError):
            return None
        return archived if manifest["contribution_id"] == contribution_id else None


def _peer_profile(*, identity_path: str | Path, holochain_agent_pubkey: str) -> dict[str, Any]:
    identity = load_identity(identity_path)
    public_key = public_key_bytes(identity)
    profile = {
        "schema_version": PEER_SCHEMA,
        "agent_id": agent_id_from_public_key(public_key),
        "signing_public_key": public_key.hex(),
        "holochain_agent_pubkey": holochain_agent_pubkey,
        "expires_at_unix_seconds": int(time.time()) + PROFILE_LIFETIME_SECONDS,
    }
    profile["signing_proof"] = identity.sign(
        PROFILE_SIGNATURE_DOMAIN + canonical_json(profile)
    ).hex()
    return profile


def register_peer_identity(
    *,
    identity_path: str | Path,
    holochain: HolochainClient,
) -> dict[str, Any]:
    profile = _peer_profile(
        identity_path=identity_path,
        holochain_agent_pubkey=holochain.local_agent_pubkey(),
    )
    existing_records = holochain.list_peer_profiles()
    other_authors = {
        verified["holochain_agent_pubkey"]
        for record in existing_records
        if isinstance(record, dict)
        and (verified := _verified_profile_record(record)) is not None
        and verified["agent_id"] == profile["agent_id"]
    }
    if other_authors - {profile["holochain_agent_pubkey"]}:
        raise ValueError("this Ed25519 identity is already bound to another Holochain agent")
    published = holochain.publish_peer_profile(profile)
    return {
        "agent_id": profile["agent_id"],
        "holochain_agent_pubkey": profile["holochain_agent_pubkey"],
        "action_hash": published["action_hash"],
    }


def peer_registration_status(
    *,
    identity_path: str | Path,
    holochain: HolochainClient,
) -> dict[str, Any]:
    identity = load_identity(identity_path)
    own_agent_id = agent_id_from_public_key(public_key_bytes(identity))
    local_holochain_agent = holochain.local_agent_pubkey()
    profile = _profile_map(holochain.list_peer_profiles()).get(own_agent_id)
    if profile is None or profile["holochain_agent_pubkey"] != local_holochain_agent:
        return {"status": "not_joined", "agent_id": own_agent_id}
    return {
        "status": "connected",
        "agent_id": own_agent_id,
        "holochain_agent_pubkey": local_holochain_agent,
    }


def _load_base_state(base_run: str | Path) -> tuple[dict[str, Any], ByteBPETokenizer, dict[str, torch.Tensor]]:
    tokenizer = ByteBPETokenizer.load(Path(base_run) / "tokenizer.json")
    _, metadata = read_checkpoint_metadata(base_run)
    model_config = ModelConfig.from_dict(metadata["model_config"])
    model = VelveteenLM(model_config).cpu()
    loaded = load_checkpoint(base_run, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    return loaded, tokenizer, state


def _loss_micros(metrics: dict[str, Any], key: str) -> int:
    value = metrics.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"contribution manifest is missing finite {key} metrics")
    result = int(round(float(value) * 1_000_000))
    if not 1 <= result <= 2**64 - 1:
        raise ValueError(f"contribution {key} cannot be represented in Holochain metadata")
    return result


def _contribution_record(holochain, manifest, cancel=None):
    """Build the DHT reference using the dataset provenance in a signed bundle."""
    dataset_id = manifest["dataset_id"]
    dataset_records = holochain.list_datasets(dataset_id)
    matching_dataset = None
    for record in dataset_records:
        dataset = record.get("dataset") if isinstance(record, dict) else None
        if isinstance(dataset, dict) and dataset.get("dataset_id") == dataset_id:
            if (dataset.get("manifest_sha256") != "sha256:" + manifest["dataset_manifest_hash"]
                    or dataset.get("license") != manifest["dataset_license"]
                    or dataset.get("source_uri") != manifest["dataset_source"]
                    or dataset.get("training_examples") != manifest["sample_count"]
                    or dataset.get("validation_examples") != manifest["validation_sample_count"]):
                continue
            matching_dataset = record
            break
    if matching_dataset is None:
        if cancel is not None and cancel.is_set():
            raise InterruptedError("dataset publication stopped")
        published = holochain.publish_dataset({
            "schema_version": 1,
            "dataset_id": dataset_id,
            "manifest_sha256": "sha256:" + manifest["dataset_manifest_hash"],
            "license": manifest["dataset_license"],
            "source_uri": manifest["dataset_source"],
            "training_examples": manifest["sample_count"],
            "validation_examples": manifest["validation_sample_count"],
        })
        dataset_action_hash = published["action_hash"]
    else:
        dataset_action_hash = matching_dataset["action_hash"]

    training = manifest["training_config"]
    metrics = manifest["metrics"]
    return {
        "schema_version": 2,
        "agent_id": manifest["agent_id"],
        "contribution_id": manifest["contribution_id"],
        "parent_checkpoint_sha256": manifest["parent_checkpoint_id"],
        "checkpoint_sha256": manifest["local_checkpoint_id"],
        "update_sha256": "sha256:" + manifest["delta_sha256"],
        "architecture_id": manifest["architecture_version"],
        "tokenizer_id": manifest["tokenizer_id"],
        "dataset_id": dataset_id,
        "dataset_action_hash": dataset_action_hash,
        "training_steps": manifest["local_steps"],
        "training_tokens": manifest["training_tokens"],
        "training_loss_micros": _loss_micros(metrics, "train_loss"),
        "validation_loss_micros": _loss_micros(metrics, "validation_loss"),
    }, dataset_action_hash


def publish_contribution_bundle(
    *,
    bundle_dir: str | Path,
    base_run: str | Path,
    identity_path: str | Path,
    share_dir: str | Path,
    holochain: HolochainClient,
    max_update_norm: float = 10.0,
    network_parent_id: str | None = None,
    cancel=None,
    store: PeerBundleStore | None = None,
) -> dict[str, Any]:
    manifest = _bundle_manifest(Path(bundle_dir), verify_delta=True)
    base_metadata, tokenizer, base_state = _load_base_state(base_run)
    if manifest["parent_checkpoint_id"] != (network_parent_id or base_metadata["checkpoint_id"]):
        raise ValueError("contribution bundle was trained from a different base checkpoint")
    own_identity = load_identity(identity_path)
    own_id = agent_id_from_public_key(public_key_bytes(own_identity))
    if manifest["agent_id"] != own_id or manifest["public_key"] != public_key_bytes(own_identity).hex():
        raise ValueError("contribution bundle is not signed by this local agent identity")
    model_config = ModelConfig.from_dict(base_metadata["model_config"])
    load_and_verify_contribution(
        Path(bundle_dir),
        expected_parent_id=(network_parent_id or base_metadata["checkpoint_id"]),
        expected_model_config_hash=sha256_bytes(canonical_json(model_config.to_dict())),
        expected_architecture_version=model_config.architecture_version,
        expected_tokenizer_id=tokenizer.tokenizer_id,
        expected_context_length=model_config.context_length,
        base_state=base_state,
        max_update_norm=max_update_norm,
    )
    return _publish_verified_bundle(bundle_dir, manifest, own_id, share_dir, holochain, cancel, store)


def _publish_verified_bundle(bundle_dir, manifest, own_id, share_dir, holochain, cancel, store):
    """Common profile binding and DHT publication after domain-specific tensor checks."""
    profile_records = holochain.list_peer_profiles()
    profiles = _profile_map(profile_records)
    own_profile = profiles.get(own_id)
    if (own_profile is None
            or own_profile["signing_public_key"] != manifest["public_key"]
            or own_profile["holochain_agent_pubkey"] != holochain.local_agent_pubkey()):
        raise ValueError("register this Ed25519 key in the Holochain peer profile before publishing contributions")
    if cancel is not None and cancel.is_set():
        raise InterruptedError("publication stopped")
    if store is None:
        store = PeerBundleStore(share_dir)
    elif store.root != Path(share_dir).expanduser():
        raise ValueError("publication store does not match the configured shared directory")
    store.register(bundle_dir)

    if cancel is not None and cancel.is_set():
        raise InterruptedError("publication stopped")
    holochain_entry, dataset_action_hash = _contribution_record(holochain, manifest, cancel)
    existing = holochain.list_contributions(manifest["parent_checkpoint_id"])
    for record in existing:
        entry = record.get("contribution") if isinstance(record, dict) else None
        if (isinstance(entry, dict) and entry.get("contribution_id") == manifest["contribution_id"]
                and record.get("holochain_agent_pubkey") == own_profile["holochain_agent_pubkey"]):
            _check_holochain_contribution(record, manifest, own_profile)
            return {
                "contribution_id": manifest["contribution_id"],
                "action_hash": record.get("action_hash"),
                "shared_dir": str(store.root),
                "transport": "holochain-p2p",
                "already_published": True,
            }
    if cancel is not None and cancel.is_set():
        raise InterruptedError("publication stopped")
    published = holochain.publish_contribution(holochain_entry, dataset_action_hash)
    return {
        "contribution_id": manifest["contribution_id"],
        "action_hash": published["action_hash"],
        "shared_dir": str(store.root),
        "transport": "holochain-p2p",
        "already_published": False,
    }


def _connected_agents(
    *,
    profiles: dict[str, dict[str, Any]],
    trusted_agent_ids: set[str],
    own_agent_id: str,
    open_network: bool,
    holochain: HolochainClient,
) -> set[str]:
    candidates = [
        (agent_id, profile)
        for agent_id, profile in profiles.items()
        if agent_id != own_agent_id and (open_network or agent_id in trusted_agent_ids)
    ]
    if not candidates:
        return set()

    connected: set[str] = set()
    for offset in range(0, len(candidates), 16):
        batch = candidates[offset:offset+16]
        try:
            results = holochain.probe_peers([profile["holochain_agent_pubkey"] for _, profile in batch])
        except (RuntimeError, TimeoutError, OSError):
            continue
        connected.update(agent for (agent, _), reachable in zip(batch, results) if reachable)
    return connected


def _write_network_status(
    status_file: str | Path,
    *,
    checkpoint_id: str | None,
    connected_nodes: int,
    poll_interval: int,
    online: bool = True,
    connected_validators: int | None = None,
    connected_contributors: int | None = None,
    known_profiles: int | None = None,
    sampled_peers: int | None = None,
    network_generation: int | None = None,
) -> None:
    path = Path(status_file).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("network status path must not be a symbolic link")
    now = int(time.time())
    payload = {
        "schema_version": 1,
        **({"network_generation": network_generation} if online and network_generation is not None else {}),
        "connected_validators": connected_validators, "connected_contributors": connected_contributors,
        "known_profiles": known_profiles, "sampled_peers": sampled_peers,
        "checkpoint_id": checkpoint_id,
        "connected_nodes": connected_nodes if online else 0,
        "updated_at_unix_seconds": now,
        "valid_until_unix_seconds": now + max(120, poll_interval * 2 + 30) if online else now,
    }
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=".network-status-", dir=path.parent)
    try:
        os.fchmod(file_descriptor, 0o600)
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def _check_holochain_contribution(record: dict[str, Any], manifest: dict[str, Any], profile: dict[str, Any]) -> None:
    entry = record.get("contribution")
    if not isinstance(entry, dict):
        raise ValueError("Holochain returned an invalid contribution entry")
    if record.get("holochain_agent_pubkey") != profile["holochain_agent_pubkey"]:
        raise ValueError("Holochain contribution author does not match the bound peer profile")
    matches = (
        entry.get("agent_id") == manifest["agent_id"] == profile["agent_id"]
        and entry.get("contribution_id") == manifest["contribution_id"]
        and entry.get("parent_checkpoint_sha256") == manifest["parent_checkpoint_id"]
        and entry.get("checkpoint_sha256") == manifest["local_checkpoint_id"]
        and entry.get("update_sha256") == "sha256:" + manifest["delta_sha256"]
        and entry.get("architecture_id") == manifest["architecture_version"]
        and entry.get("tokenizer_id") == manifest["tokenizer_id"]
        and entry.get("dataset_id") == manifest["dataset_id"]
        and entry.get("training_steps") == manifest["local_steps"]
        and entry.get("training_tokens") == manifest["training_tokens"]
    )
    if not matches:
        raise ValueError("downloaded contribution does not match its Holochain record")
    metrics = manifest.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("downloaded contribution metrics are malformed")
    if (entry.get("training_loss_micros") != _loss_micros(metrics, "train_loss")
            or entry.get("validation_loss_micros") != _loss_micros(metrics, "validation_loss")):
        raise ValueError("downloaded contribution metrics do not match its Holochain record")


def _incoming_usage(root: Path) -> tuple[int, int]:
    bundle_count = 0
    total_bytes = 0
    for bundle in root.iterdir():
        if bundle.is_symlink():
            raise ValueError(f"incoming directory contains a symbolic link: {bundle.name}")
        if not bundle.is_dir():
            continue
        if not bundle.name.startswith((".peer-download-", ".peer-transfer-")):
            bundle_count += 1
        for item in bundle.rglob("*"):
            info = item.lstat()
            if stat.S_ISDIR(info.st_mode):
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"incoming bundle contains a non-regular file: {item.name}")
            total_bytes += info.st_size
    return bundle_count, total_bytes


def _incoming_reserved_bytes(root: Path) -> int:
    reserved = 0
    for staging in root.glob(".peer-transfer-*"):
        if staging.is_symlink() or not staging.is_dir():
            continue
        state_path = staging / "state.json"
        if not state_path.is_file() or state_path.is_symlink():
            continue
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            expected = state.get("delta_bytes") if isinstance(state, dict) else None
            if isinstance(expected, bool) or not isinstance(expected, int) or expected < 1:
                continue
            received = sum(
                part.lstat().st_size
                for part in (staging / "chunks").glob("*.part")
                if part.is_file() and not part.is_symlink()
            )
            reserved += max(0, expected - received)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
    return reserved


class PeerTransferInbox:
    manifest_limit = MAX_MANIFEST_BYTES
    update_limit = MAX_CONTRIBUTION_BYTES

    def __init__(
        self,
        *,
        base_run: str | Path,
        identity_path: str | Path,
        output_dir: str | Path,
        shared_dir: str | Path,
        holochain: HolochainClient,
        trusted_agent_ids: set[str],
        open_network: bool,
        max_update_norm: float,
        network_parent_id: str | None = None,
    ) -> None:
        self.base_run = Path(base_run).expanduser()
        self.identity_path = Path(identity_path).expanduser()
        self.output = Path(output_dir).expanduser()
        self.output.mkdir(parents=True, exist_ok=True)
        if self.output.is_symlink() or not self.output.is_dir():
            raise ValueError("incoming contribution path must be a real directory")
        self.holochain = holochain
        self.trusted_agent_ids = set(trusted_agent_ids)
        self.open_network = open_network
        self.max_update_norm = max_update_norm
        self.store = self._make_store(shared_dir)
        self._configure_base(network_parent_id)
        self._lock = threading.RLock()
        self._pending_requests: dict[str, float] = {}
        self.errors = {}
        self.attempts = {}
        self._requested_sources = {}
        self._acknowledged: set[tuple[str, str]] = set()
        self._serve_slots = threading.BoundedSemaphore(2)
        self._serving_transfers: set[tuple[str, str]] = set()
        self._profile_cache: dict[str, dict[str, Any]] = {}
        self._profile_cache_until = 0.0

    def _make_store(self, shared_dir):
        return PeerBundleStore(shared_dir)

    def _configure_base(self, network_parent_id):
        self.base_metadata, self.tokenizer, self.base_state = _load_base_state(self.base_run)
        self.network_parent_id = network_parent_id or self.base_metadata["checkpoint_id"]
        self.model_config = ModelConfig.from_dict(self.base_metadata["model_config"])

    def should_request(self, contribution_id: str, *, retry_seconds: int = 180) -> bool:
        if (self.output / contribution_id[7:]).is_dir():
            return False
        now = time.monotonic()
        with self._lock:
            previous = self._pending_requests.get(contribution_id)
            if previous is not None and now - previous < retry_seconds:
                return False
            self._pending_requests[contribution_id] = now
            self.attempts[contribution_id] = self.attempts.get(contribution_id, 0) + 1
            return True

    def handle_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("event")
        if event_type == "ack":
            peer_key = event.get("from_agent")
            contribution_id = event.get("contribution_id")
            if isinstance(peer_key, str) and _is_sha256_id(contribution_id):
                with self._lock:
                    if (peer_key, contribution_id) not in self._serving_transfers:
                        return
                    self._acknowledged.add((peer_key, contribution_id))
                print(json.dumps({
                    "status": "p2p_transfer_acknowledged",
                    "from_agent": peer_key,
                    "contribution_id": contribution_id,
                }), flush=True)
            return
        if event_type == "request":
            self._handle_request(event)
            return
        if event_type == "transfer":
            self._handle_transfer(event)

    def _wait_for_transfer_ack(self, peer_key: str, contribution_id: str, timeout: int) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if (peer_key, contribution_id) in self._acknowledged:
                    return True
            time.sleep(0.25)
        with self._lock:
            return (peer_key, contribution_id) in self._acknowledged

    def _peer_profile(self, holochain_agent_pubkey: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            if now >= self._profile_cache_until:
                self._profile_cache = _profile_map(self.holochain.list_peer_profiles())
                self._profile_cache_until = now + 30
            profile = next(
                (item for item in self._profile_cache.values()
                 if item["holochain_agent_pubkey"] == holochain_agent_pubkey),
                None,
            )
        if profile is not None and not self.open_network and profile["agent_id"] not in self.trusted_agent_ids:
            return None
        return profile

    def _handle_request(self, event: dict[str, Any]) -> None:
        source_agent = event.get("from_agent")
        contribution_id = event.get("contribution_id")
        if not isinstance(source_agent, str) or not _is_sha256_id(contribution_id):
            return
        try:
            if self._peer_profile(source_agent) is None:
                return
        except Exception as exc:
            print(f"Could not authenticate Holochain transfer request: {exc}", flush=True)
            return
        transfer_key = (source_agent, contribution_id)
        with self._lock:
            if transfer_key in self._serving_transfers or not self._serve_slots.acquire(blocking=False):
                return
            self._serving_transfers.add(transfer_key)

        def serve() -> None:
            try:
                # The bridge reopens the manifest for each acknowledgement retry.
                with shared_lease(self.store.root):
                    bundle = self.store.get(contribution_id)
                    if bundle is not None:
                        self._send_bundle(source_agent, contribution_id, bundle)
            except Exception as exc:
                print(f"Holochain transfer to {source_agent} failed: {exc}", flush=True)
            finally:
                with self._lock:
                    # A later authenticated request may be recovering a lost cache.
                    self._acknowledged.discard(transfer_key)
                    self._serving_transfers.discard(transfer_key)
                self._serve_slots.release()

        threading.Thread(target=serve, name="velveteen-p2p-send", daemon=True).start()

    def _send_bundle(self, source_agent: str, contribution_id: str, bundle: Path) -> None:
        result = self.holochain.push_contribution_transfer(
            remote_agent_pubkey=source_agent,
            bundle_dir=bundle,
            contribution_id=contribution_id,
        )
        print(json.dumps({"status": "p2p_transfer_sent", **result}, ensure_ascii=False), flush=True)
        for attempt in range(TRANSFER_ACK_RETRY_COUNT + 1):
            if self._wait_for_transfer_ack(source_agent, contribution_id, TRANSFER_ACK_WAIT_SECONDS):
                break
            if attempt == TRANSFER_ACK_RETRY_COUNT:
                print(json.dumps({
                    "status": "p2p_transfer_ack_unconfirmed",
                    "from_agent": source_agent,
                    "contribution_id": contribution_id,
                }), flush=True)
                break
            retry = self.holochain.retry_contribution_transfer_ack(
                remote_agent_pubkey=source_agent,
                bundle_dir=bundle,
                contribution_id=contribution_id,
            )
            print(json.dumps({
                "status": "p2p_transfer_ack_retry",
                "attempt": attempt + 1,
                **retry,
            }, ensure_ascii=False), flush=True)

    def _handle_transfer(self, event: dict[str, Any]) -> None:
        source_agent = event.get("from_agent")
        signal = event.get("signal")
        if not isinstance(source_agent, str) or not isinstance(signal, dict):
            return
        try:
            if self._peer_profile(source_agent) is None:
                return
            signal_type = signal.get("type")
            contribution_id = signal.get("contribution_id")
            if not _is_sha256_id(contribution_id):
                raise ValueError("transfer contribution ID is malformed")
            if source_agent not in self._requested_sources.get(contribution_id, ()):
                return
            destination = self.output / contribution_id[7:]
            if destination.is_dir():
                existing = _bundle_manifest(destination, verify_delta=True)
                if existing["contribution_id"] != contribution_id:
                    raise ValueError("existing incoming directory contains a different contribution")
                self.store.register(destination)
                self.holochain.acknowledge_contribution_transfer(source_agent, contribution_id)
                return
            staging = self.output / f".peer-transfer-{contribution_id[7:]}"
            if staging.exists() and (staging.is_symlink() or not staging.is_dir()):
                raise ValueError("transfer staging path is not a real directory")
            if signal_type == "manifest":
                raw_manifest = base64.b64decode(signal.get("manifest_json", ""), validate=True)
                manifest = json.loads(raw_manifest.decode("utf-8"))
                if (not isinstance(manifest, dict)
                        or manifest.get("contribution_id") != contribution_id
                        or isinstance(manifest.get("delta_bytes"), bool)
                        or not isinstance(manifest.get("delta_bytes"), int)
                        or not 1 <= manifest["delta_bytes"] <= self.update_limit
                        or len(raw_manifest) > self.manifest_limit):
                    raise ValueError("transfer manifest is malformed or too large")
                expected_chunks = math.ceil(manifest["delta_bytes"] / TRANSFER_CHUNK_BYTES)
                if signal.get("total_chunks") != expected_chunks or expected_chunks > 512:
                    raise ValueError("transfer chunk count does not match the manifest")
                if not staging.exists():
                    _, used_bytes = _incoming_usage(self.output)
                    reserved_bytes = _incoming_reserved_bytes(self.output)
                    if (used_bytes + reserved_bytes + manifest["delta_bytes"] + len(raw_manifest)
                            > MAX_INCOMING_BYTES):
                        raise ValueError("incoming contribution storage limit has been reached")
                    active = sum(
                        1 for path in self.output.glob(".peer-transfer-*")
                        if path.is_dir() and not path.is_symlink()
                    )
                    if active >= MAX_ACTIVE_TRANSFER_COUNT:
                        raise ValueError("too many contribution transfers are already in progress")
                    staging.mkdir(mode=0o700)
                    (staging / "chunks").mkdir(mode=0o700)
                manifest_path = staging / "manifest.json"
                if manifest_path.exists() and manifest_path.read_bytes() != raw_manifest:
                    raise ValueError("conflicting manifests were received for one contribution ID")
                manifest_path.write_bytes(raw_manifest)
                state = json.loads((staging / "state.json").read_text(encoding="utf-8")) if (staging / "state.json").exists() else {}
                state.update({"total_chunks": expected_chunks, "delta_bytes": manifest["delta_bytes"]})
                (staging / "state.json").write_text(json.dumps(state), encoding="utf-8")
            elif signal_type == "chunk":
                state_path = staging / "state.json"
                if not state_path.is_file():
                    return
                state = json.loads(state_path.read_text(encoding="utf-8"))
                chunk_index = signal.get("chunk_index")
                if (signal.get("total_chunks") != state.get("total_chunks")
                        or isinstance(chunk_index, bool)
                        or not isinstance(chunk_index, int)
                        or not 0 <= chunk_index < state["total_chunks"]):
                    raise ValueError("transfer chunk index is invalid")
                chunk = base64.b64decode(signal.get("bytes", ""), validate=True)
                expected_length = min(TRANSFER_CHUNK_BYTES, state["delta_bytes"] - chunk_index * TRANSFER_CHUNK_BYTES)
                if len(chunk) != expected_length:
                    raise ValueError("transfer chunk has the wrong length")
                chunks_dir = staging / "chunks"
                chunk_path = chunks_dir / f"{chunk_index:06d}.part"
                if chunk_path.exists():
                    if chunk_path.read_bytes() != chunk:
                        raise ValueError("conflicting bytes were received for a contribution chunk")
                else:
                    chunk_path.write_bytes(chunk)
            else:
                return
            # Signals can arrive in a different order than their send calls.
            if signal_type == "manifest" or len(list(chunks_dir.iterdir())) == state["total_chunks"]:
                try:
                    self._complete_if_ready(staging, contribution_id, source_agent)
                except ValueError:
                    # Invalid assembled bytes must not occupy a transfer slot or
                    # prevent a clean retry from an independent validator replica.
                    shutil.rmtree(staging, ignore_errors=True)
                    raise
        except Exception as exc:
            cid = signal.get("contribution_id")
            if isinstance(cid, str) and cid in self._pending_requests:
                self.errors[cid] = str(exc)[:240]
            print(f"Rejected Holochain transfer signal: {str(exc)[:300]}", flush=True)

    def _complete_if_ready(self, staging: Path, contribution_id: str, source_agent: str) -> None:
        state_path = staging / "state.json"
        manifest_path = staging / "manifest.json"
        if not state_path.is_file() or not manifest_path.is_file():
            return
        state = json.loads(state_path.read_text(encoding="utf-8"))
        chunks_dir = staging / "chunks"
        chunk_paths = [chunks_dir / f"{index:06d}.part" for index in range(state["total_chunks"])]
        if not all(path.is_file() for path in chunk_paths):
            return
        incoming_count, incoming_bytes = _incoming_usage(self.output)
        if incoming_count >= MAX_INCOMING_BUNDLES or incoming_bytes > MAX_INCOMING_BYTES:
            raise ValueError("incoming contribution storage limit has been reached")
        completed = Path(tempfile.mkdtemp(prefix=".peer-download-", dir=self.output))
        try:
            shutil.copyfile(manifest_path, completed / "manifest.json")
            with (completed / "update.safetensors").open("wb") as update:
                for part in chunk_paths:
                    with part.open("rb") as stream:
                        shutil.copyfileobj(stream, update, length=TRANSFER_CHUNK_BYTES)
                update.flush()
                os.fsync(update.fileno())
            manifest = _bundle_manifest(completed, verify_delta=True)
            if manifest["contribution_id"] != contribution_id:
                raise ValueError("assembled contribution ID does not match its transfer")
            if manifest["parent_checkpoint_id"] != self.network_parent_id:
                raise ValueError("contribution was trained from a different base checkpoint")
            contributor_profile = _profile_map(self.holochain.list_peer_profiles()).get(manifest["agent_id"])
            if contributor_profile is None:
                raise ValueError("contributor has no valid Holochain peer profile")
            record = next((item for item in self.holochain.list_contributions(self.network_parent_id)
                           if item.get("holochain_agent_pubkey") == contributor_profile["holochain_agent_pubkey"]
                           and item.get("contribution", {}).get("agent_id") == manifest["agent_id"]
                           and item["contribution"].get("contribution_id") == contribution_id), None)
            if record is None:
                raise ValueError("the bound author's contribution metadata is not available yet")
            _check_holochain_contribution(record, manifest, contributor_profile)
            self._retain_verified(completed, manifest)
            self.errors.pop(contribution_id, None)
            shutil.rmtree(staging, ignore_errors=True)
            self.holochain.acknowledge_contribution_transfer(source_agent, contribution_id)
            print(json.dumps({"status": "p2p_transfer_received", "contribution_id": contribution_id}, ensure_ascii=False), flush=True)
        finally:
            shutil.rmtree(completed, ignore_errors=True)

    def _retain_verified(self, completed, manifest):
        load_and_verify_contribution(
            completed,
            expected_parent_id=self.network_parent_id,
            expected_model_config_hash=sha256_bytes(canonical_json(self.base_metadata["model_config"])),
            expected_architecture_version=self.model_config.architecture_version,
            expected_tokenizer_id=self.tokenizer.tokenizer_id,
            expected_context_length=self.model_config.context_length,
            base_state=self.base_state,
            max_update_norm=self.max_update_norm,
        )
        destination = self.output / manifest["contribution_id"][7:]
        if not destination.exists():
            os.rename(completed, destination)
        self.store.register(destination)


def sync_contributions(
    *,
    base_run: str | Path,
    identity_path: str | Path,
    output_dir: str | Path,
    trusted_agent_ids: set[str],
    holochain: HolochainClient,
    max_update_norm: float = 10.0,
    open_network: bool = False,
    inbox: PeerTransferInbox | None = None,
    replica_ids: set[str] | None = None,
    indexed_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    del max_update_norm  # Incoming artifacts are validated by PeerTransferInbox after assembly.
    if open_network and trusted_agent_ids:
        raise ValueError("--open-network cannot be combined with --trusted-agent")
    if not open_network and not trusted_agent_ids:
        raise ValueError("provide --trusted-agent or enable --open-network")
    for agent_id in trusted_agent_ids:
        if not _is_sha256_id(agent_id):
            raise ValueError(f"invalid trusted agent ID: {agent_id}")
    _, base_metadata = read_checkpoint_metadata(base_run)
    base_id = inbox.network_parent_id if inbox is not None else base_metadata["checkpoint_id"]
    own_identity = load_identity(identity_path)
    own_agent_id = agent_id_from_public_key(public_key_bytes(own_identity))
    profiles = _profile_map(holochain.list_peer_profiles())
    own_profile = profiles.get(own_agent_id)
    if own_profile is None or own_profile["holochain_agent_pubkey"] != holochain.local_agent_pubkey():
        raise ValueError("register this local Ed25519 key in its Holochain peer profile before syncing")
    output = Path(output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    if output.is_symlink() or not output.is_dir():
        raise ValueError("incoming contribution path must be a real directory")
    records = holochain.list_contributions(base_id) if indexed_records is None else indexed_records
    requested: list[str] = []
    skipped: list[str] = []
    rejected: list[dict[str, str]] = []
    incoming_bundle_count, incoming_bytes = _incoming_usage(output)
    limited = False
    for record in records:
        entry = record.get("contribution") if isinstance(record, dict) else None
        if not isinstance(entry, dict):
            continue
        agent_id = entry.get("agent_id")
        contribution_id = entry.get("contribution_id")
        if not _is_sha256_id(agent_id) or not _is_sha256_id(contribution_id):
            rejected.append({"contribution_id": str(contribution_id), "reason": "malformed Holochain identity or ID"})
            continue
        if agent_id == own_agent_id or (not open_network and agent_id not in trusted_agent_ids):
            skipped.append(contribution_id)
            continue
        profile = profiles.get(agent_id)
        remote_agent_pubkey = record.get("holochain_agent_pubkey")
        if (profile is None or profile["holochain_agent_pubkey"] != remote_agent_pubkey
                or not isinstance(remote_agent_pubkey, str)):
            rejected.append({"contribution_id": contribution_id, "reason": "Holochain author has no matching signed peer profile"})
            continue
        destination = output / contribution_id[7:]
        if destination.is_dir():
            # Repair the shared cache if a previous process exited after committing the inbox.
            if inbox is not None and inbox.store.get(contribution_id) is None:
                try:
                    manifest = _bundle_manifest(destination, verify_delta=True)
                    _check_holochain_contribution(record, manifest, profile)
                    if manifest["parent_checkpoint_id"] != base_id:
                        raise ValueError("cached update belongs to a different parent")
                    inbox.store.register(destination)
                except (OSError, ValueError) as exc:
                    rejected.append({"contribution_id": contribution_id, "reason": str(exc)[:400]})
                    continue
            skipped.append(contribution_id)
            continue
        if (len(requested) >= MAX_DOWNLOADS_PER_SYNC
                or incoming_bundle_count >= MAX_INCOMING_BUNDLES
                or incoming_bytes >= MAX_INCOMING_BYTES):
            limited = True
            break
        if inbox is not None and not inbox.should_request(contribution_id, retry_seconds=30 if replica_ids else 180):
            skipped.append(contribution_id)
            continue
        try:
            targets = [remote_agent_pubkey] + [profiles[agent]["holochain_agent_pubkey"]
                      for agent in sorted(replica_ids or ()) if agent in profiles and agent not in (own_agent_id, agent_id)]
            attempt = inbox.attempts[contribution_id] if inbox and replica_ids else 1
            target = targets[(attempt - 1) % len(targets)]
            if inbox is not None:
                inbox._requested_sources.setdefault(contribution_id, set()).add(target)
            holochain.request_contribution_transfer(target, contribution_id)
            requested.append(contribution_id)
        except Exception as exc:
            rejected.append({"contribution_id": contribution_id, "reason": str(exc)[:400]})
    return {
        "parent_checkpoint_id": base_id,
        "downloaded": [],
        "requested": requested,
        "skipped": skipped,
        "rejected": rejected,
        "limited": limited,
        "output_dir": str(output),
    }


def run_peer_node(
    *,
    identity_path: str | Path,
    base_run: str | Path | None,
    shared_dir: str | Path,
    incoming_dir: str | Path,
    network_status_file: str | Path = "artifacts/peer-node/network-status.json",
    trusted_agent_ids: set[str],
    holochain: HolochainClient,
    open_network: bool = False,
    poll_interval: int = 60,
    max_update_norm: float = 10.0,
    active_registry: Path | None = None,
    learning: Any = None,
    synchronization: Any = None,
    evolution: bool = False,
    experts: bool = False,
) -> None:
    network_parent_id = None
    if experts and not evolution:
        raise ValueError("expert replication requires local evolution")
    if evolution:
        from .evolution import address
        from .generations import model_identity
        if (not open_network or not base_run or active_registry or synchronization or learning or trusted_agent_ids):
            raise ValueError("evolution requires a fixed seed and open peer transfers only")
        seed = model_identity(Path(base_run).expanduser())
        network_parent_id = address(seed)
    if active_registry is not None and synchronization is None:
        from .generations import ActiveModelRegistry

        registry = ActiveModelRegistry(active_registry)
        active = registry.read()["active"]
        base_run = Path(active["run"])
        if learning is not None:
            network_parent_id = active["model_id"]
        if read_checkpoint_metadata(base_run)[1]["checkpoint_id"] != active["checkpoint_id"]:
            raise ValueError("peer checkpoint does not match the active registry")
    else:
        registry = synchronization.registry if synchronization else None
    if not 15 <= poll_interval <= 3_600:
        raise ValueError("peer poll interval must be between 15 and 3600 seconds")
    if len(trusted_agent_ids) > MAX_PEER_PROFILES:
        raise ValueError(f"peer trust allowlist exceeds {MAX_PEER_PROFILES} agents")
    if open_network and trusted_agent_ids:
        raise ValueError("--open-network cannot be combined with --trusted-agent")
    if not open_network and not trusted_agent_ids and synchronization is None:
        raise ValueError("provide --trusted-agent or enable --open-network")
    for agent_id in trusted_agent_ids:
        if not _is_sha256_id(agent_id):
            raise ValueError(f"invalid trusted agent ID: {agent_id}")

    identity = load_identity(identity_path)
    own_agent_id = agent_id_from_public_key(public_key_bytes(identity))
    own_holochain_agent = holochain.local_agent_pubkey()
    base_checkpoint_id = None
    pilot = None
    if registry is None and learning is None and base_run is not None and not evolution:
        from .pilot import configured_head, PilotPeer
        head = configured_head(network_status_file, base_run)
        if head:
            pilot = PilotPeer(head, identity_path, own_agent_id)
            state = head.read()
            base_run = Path(state["active"]["run"])
            if state["pilot_status"] != "waiting_for_policy":
                network_parent_id = state["active"]["model_id"]
                max_update_norm = head.policy.rounds.max_update_norm
    if base_run is not None and synchronization is None:
        _, base_metadata = read_checkpoint_metadata(base_run)
        base_checkpoint_id = base_metadata.get("checkpoint_id")
        if not _is_sha256_id(base_checkpoint_id):
            raise ValueError("base checkpoint metadata contains an invalid checkpoint ID")

    if synchronization and synchronization.policy.rounds:
        # Validators fetch every registered author's updates. A contributor
        # only needs to serve its own files to the two enrolled validators.
        if learning and learning.validator:
            trusted_agent_ids = set()
            open_network = True
        else:
            trusted_agent_ids = set(synchronization.policy.members) - {own_agent_id}
        max_update_norm = synchronization.policy.rounds.max_update_norm

    records = holochain.list_peer_profiles()
    if synchronization is not None:
        bindings = {binding["holochain_agent_pubkey"] for record in records if isinstance(record, dict)
                    and (binding := _verified_profile_record(record)) and binding["agent_id"] == own_agent_id}
        if bindings != {own_holochain_agent}:
            raise ValueError("synchronization requires an explicitly enrolled identity bound to this conductor")
    profiles = _profile_map(records)
    existing = profiles.get(own_agent_id)
    if existing is not None and existing["holochain_agent_pubkey"] != own_holochain_agent:
        raise ValueError("this Ed25519 identity is already bound to another Holochain agent")
    own_profile = existing
    if (own_profile is None
            or own_profile["signing_public_key"] != public_key_bytes(identity).hex()
            or own_profile["expires_at_unix_seconds"] <= int(time.time()) + PROFILE_LIFETIME_SECONDS // 2):
        profile_value = _peer_profile(identity_path=identity_path, holochain_agent_pubkey=own_holochain_agent)
        published = holochain.publish_peer_profile(profile_value)
        own_profile = {**profile_value, "action_hash": published["action_hash"]}
        profiles[own_agent_id] = own_profile

    inbox = None
    if synchronization is None and base_run is not None:
        inbox = PeerTransferInbox(
            base_run=base_run, identity_path=identity_path, output_dir=incoming_dir,
            shared_dir=shared_dir, holochain=holochain, trusted_agent_ids=trusted_agent_ids,
            open_network=open_network, max_update_norm=max_update_norm, network_parent_id=network_parent_id,
        )
    replicas = None
    generations = None
    if evolution:
        from .evolution_generation import GenerationReports
        generations = GenerationReports(seed, own_agent_id, identity, shared_dir, poll_interval)
    if experts:
        from .expert_exchange import ReplicaInbox
        replicas = ReplicaInbox(seed, own_agent_id, base_run, identity_path, shared_dir, holochain)
    stop_reader = threading.Event()

    def read_signals(process: Any) -> None:
        if process.stdout is None:
            return
        for line in process.stdout:
            if stop_reader.is_set():
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict):
                continue
            if pilot and pilot.votes and pilot.votes.handle(event):
                continue
            if generations and generations.handle(event):
                continue
            if event.get("event") == "checkpoint" and synchronization is not None:
                synchronization.handle(event)
            elif event.get("event") in {"transfer", "request", "ack"} and inbox is not None:
                receiver = replicas if replicas and replicas.handles(event) else inbox
                receiver.handle_event(event)

    def start_signal_listener() -> tuple[Any, threading.Thread]:
        process = holochain.start_transfer_signal_listener()
        reader_thread = threading.Thread(
            target=read_signals,
            args=(process,),
            name="velveteen-holochain-signal-reader",
            daemon=True,
        )
        reader_thread.start()
        return process, reader_thread

    signal_process, reader = start_signal_listener()
    provider_workers = []
    if synchronization is not None and synchronization.provide:
        provider_workers = synchronization.start_provider(holochain, stop_reader)
    print(json.dumps({
        "status": "peer_online",
        "transport": "holochain-p2p",
        "agent_id": own_agent_id,
        "holochain_agent_pubkey": own_holochain_agent,
        "shared_dir": str(Path(shared_dir).resolve()),
    }), flush=True)

    failures = 0

    def wait_for_poll() -> None:
        if synchronization is None and pilot is None:
            time.sleep(poll_interval)
            return
        marker = pilot.control.request if pilot else synchronization.registry.path.with_suffix(".sync-request")
        interval = max(poll_interval, min(300, 15 * 2 ** min(failures, 5))) if failures else poll_interval
        if pilot and pilot.worker and not pilot.control.is_set() and not failures:
            interval = min(interval, 15)
        deadline = time.monotonic() + interval
        while time.monotonic() < deadline:
            if marker.exists():
                marker.unlink(missing_ok=True)
                return
            time.sleep(min(1, max(0, deadline - time.monotonic())))

    leases = ExitStack()
    try:
        if inbox is not None and registry is None and learning is None:
            history = inbox.store.root / ".pilot-history"
            history.mkdir(exist_ok=True, mode=0o700)
            leases.enter_context(shared_lease(history))
        while True:
            try:
                if signal_process.poll() is not None:
                    print("Holochain transfer listener exited; reconnecting.", flush=True)
                    signal_process, reader = start_signal_listener()
                discovered = _profile_map(holochain.list_peer_profiles())
                pilot_profiles = discovered.copy() if pilot else None
                discovered[own_agent_id] = own_profile
                if own_profile["expires_at_unix_seconds"] <= int(time.time()) + PROFILE_LIFETIME_SECONDS // 2:
                    refreshed = _peer_profile(identity_path=identity_path, holochain_agent_pubkey=own_holochain_agent)
                    published = holochain.publish_peer_profile(refreshed)
                    own_profile = {**refreshed, "action_hash": published["action_hash"]}
                if synchronization is not None:
                    synchronization.update_peers(discovered, own_holochain_agent, own_agent_id)
                sampled = (synchronization and synchronization.policy.education
                           and "legacy" in synchronization.policy.education)
                candidates = synchronization.providers if sampled else discovered
                observed = {"known_profiles": len(discovered),
                            "sampled_peers": len(candidates) - int(own_agent_id in candidates)} if sampled else {}
                connected = _connected_agents(
                    profiles=candidates,
                    trusted_agent_ids=trusted_agent_ids,
                    own_agent_id=own_agent_id,
                    open_network=open_network or synchronization is not None,
                    holochain=holochain,
                )
                if synchronization is not None:
                    if learning and learning.dynamic and not learning.validator:
                        synchronization.participant_role = "training contributor"
                    active = synchronization.tick(holochain)
                    if active is None:
                        failures = 0
                        _write_network_status(network_status_file, checkpoint_id=base_checkpoint_id,
                                              connected_nodes=1 + len(connected), poll_interval=poll_interval, **observed)
                        wait_for_poll()
                        continue
                elif pilot:
                    active = pilot.refresh(holochain, pilot_profiles, leases)
                    if active:
                        max_update_norm = pilot.worker.policy.rounds.max_update_norm
                else:
                    active = registry.read()["active"] if registry is not None else None
                if active and (active["checkpoint_id"] != base_checkpoint_id or inbox is None
                               or ((learning or synchronization or pilot) and inbox.network_parent_id != active["model_id"])):
                    next_base = Path(active["run"])
                    if read_checkpoint_metadata(next_base)[1]["checkpoint_id"] != active["checkpoint_id"]:
                        raise ValueError("peer checkpoint does not match the active registry")
                    inbox = PeerTransferInbox(
                        base_run=next_base, identity_path=identity_path, output_dir=incoming_dir,
                        shared_dir=shared_dir, holochain=holochain, trusted_agent_ids=trusted_agent_ids,
                        open_network=open_network, max_update_norm=max_update_norm,
                        network_parent_id=active["model_id"] if learning or synchronization or pilot else None,
                    )
                    base_run = next_base
                    base_checkpoint_id = active["checkpoint_id"]
                submitting = None
                indexed_records = None
                if generations:
                    try:
                        indexed_records = holochain.list_contributions(network_parent_id)
                        observed["network_generation"] = generations.poll(holochain, discovered, connected, indexed_records)
                    except (OSError, RuntimeError, ValueError):
                        # The presence file and ordinary transfer loop remain independent.
                        pass
                if synchronization and synchronization.policy.rounds:
                    indexed = holochain.list_contributions(active["model_id"])
                    submitting = {row["contribution"]["agent_id"] for row in indexed
                                  if discovered.get(row["contribution"]["agent_id"], {}).get("holochain_agent_pubkey")
                                  == row["holochain_agent_pubkey"]}
                _write_network_status(
                    network_status_file,
                    checkpoint_id=base_checkpoint_id,
                    connected_nodes=1 + len(connected),
                    poll_interval=poll_interval,
                    connected_validators=(len((connected | {own_agent_id}) & synchronization.policy.members)
                                          if synchronization else len((connected | {own_agent_id}) & pilot.worker.policy.members)
                                          if pilot and pilot.worker else None),
                    connected_contributors=(len((connected | {own_agent_id}) & submitting)
                                            if submitting is not None else None),
                    **observed,
                )
                if inbox is None:
                    raise RuntimeError("no verified checkpoint is available")
                if replicas is not None:
                    try:
                        replicas.sync(connected)
                    except Exception as exc:
                        print(f"Expert discovery failed: {str(exc)[:240]}", flush=True)
                inbox.store.refresh()
                if (trusted_agent_ids or open_network) and not (synchronization and synchronization.policy.rounds
                                                               and not (learning and learning.validator)):
                    sync_result = sync_contributions(
                        base_run=base_run,
                        identity_path=identity_path,
                        output_dir=incoming_dir,
                        trusted_agent_ids=trusted_agent_ids,
                        holochain=holochain,
                        max_update_norm=max_update_norm,
                        open_network=open_network,
                        inbox=inbox,
                        indexed_records=indexed_records,
                        replica_ids=synchronization.policy.members if synchronization and synchronization.policy.rounds else None,
                    )
                    if sync_result["requested"] or sync_result["rejected"] or sync_result["limited"]:
                        print(json.dumps({"status": "peer_sync", **sync_result}, ensure_ascii=False), flush=True)

                if pilot:
                    pilot.tick(holochain, inbox, incoming_dir, active)
                if learning is not None:
                    learning.connected_validators = (len((connected | {own_agent_id}) & synchronization.policy.members)
                                                     if synchronization else None)
                    learning.transfer_errors = dict(inbox.errors)
                    learning.tick(holochain, inbox.store.root, Path(incoming_dir))
                failures = 0
            except Exception as exc:
                if pilot or learning and getattr(learning, "education", None):
                    failures += 1
                if synchronization is not None:
                    synchronization.status_error(exc)
                print(f"Holochain peer cycle failed: {exc}", flush=True)
            wait_for_poll()
    except KeyboardInterrupt:
        print("Stopping Velveteen Holochain peer service", flush=True)
    finally:
        stop_reader.set()
        leases.close()
        for worker in provider_workers:
            worker.join(timeout=2)
        signal_process.terminate()
        try:
            signal_process.wait(timeout=5)
        except Exception:
            signal_process.kill()
        reader.join(timeout=5)
        holochain.close()
        _write_network_status(
            network_status_file,
            checkpoint_id=base_checkpoint_id,
            connected_nodes=0,
            poll_interval=poll_interval,
            online=False,
        )
