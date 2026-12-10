from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import math
import os
import secrets
import shutil
import socket
import ssl
import stat
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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

PEER_SCHEMA = 1
PROFILE_LIFETIME_SECONDS = 86_400
MAX_PROFILE_FUTURE_SECONDS = 86_400
MAX_PEER_PROFILES = 10_000
MAX_SHARED_BUNDLES = 2_000
MAX_SHARED_BYTES = 512 * 1024 * 1024
MAX_INCOMING_BUNDLES = 2_000
MAX_INCOMING_BYTES = 512 * 1024 * 1024
MAX_DOWNLOADS_PER_SYNC = 10
MAX_CLOCK_SKEW_SECONDS = 300
MAX_REPLAY_NONCES = 20_000
MAX_AGENT_REQUESTS_PER_MINUTE = 120
MAX_ACTIVE_PEER_REQUESTS = 64
PEER_REQUEST_SOCKET_TIMEOUT_SECONDS = 30
PEER_TIMEOUT_SECONDS = 120
MAX_UPLOADS_IN_FLIGHT = 2
PROFILE_SIGNATURE_DOMAIN = b"velveteen-peer-profile-v1\n"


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


def _validate_endpoint(endpoint_url: str) -> tuple[str, int]:
    parsed = urlsplit(endpoint_url)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
    ):
        raise ValueError("peer endpoint must be a root HTTPS URL without credentials or query parameters")
    hostname = parsed.hostname.rstrip(".").lower()
    if hostname == "localhost" or hostname.endswith(".localhost"):
        raise ValueError("advertised peer endpoint must be reachable by other agents")
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        if hostname and all(char.isdigit() or char == "." for char in hostname):
            raise ValueError("advertised peer endpoint has a malformed IP address")
        address = None
    if address is not None and (
        address.is_loopback or address.is_unspecified or address.is_multicast or address.is_link_local
    ):
        raise ValueError("advertised peer endpoint must not use a loopback, unspecified, multicast, or link-local address")
    try:
        port = parsed.port or 443
    except ValueError as exc:
        raise ValueError("peer endpoint has an invalid port") from exc
    if not 1 <= port <= 65535:
        raise ValueError("peer endpoint has an invalid port")
    return parsed.hostname, port


def _verified_profile_record(record: dict[str, Any]) -> dict[str, Any] | None:
    profile = record.get("profile")
    author = record.get("holochain_agent_pubkey")
    if not isinstance(profile, dict) or not isinstance(author, str):
        return None
    agent_id = profile.get("agent_id")
    public_hex = profile.get("signing_public_key")
    endpoint = profile.get("endpoint_url")
    cert_hash = profile.get("tls_cert_sha256")
    expires = profile.get("expires_at_unix_seconds")
    proof_hex = profile.get("signing_proof")
    claimed_author = profile.get("holochain_agent_pubkey")
    if (profile.get("schema_version") != PEER_SCHEMA
            or not _is_sha256_id(agent_id)
            or not _is_hex(public_hex, 64)
            or not _is_hex(cert_hash, 64)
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
        _validate_endpoint(endpoint)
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
        "endpoint_url": endpoint.rstrip("/"),
        "tls_cert_sha256": cert_hash,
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


def _request_bytes(method: str, path: str, timestamp: str, nonce: str, agent_id: str,
                   holochain_agent_pubkey: str) -> bytes:
    return (
        "velveteen-peer-v1\n"
        f"{method}\n{path}\n{timestamp}\n{nonce}\n{agent_id}\n{holochain_agent_pubkey}\n"
    ).encode("utf-8")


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
                current = list(self._bundles.values())
            if len(current) >= MAX_SHARED_BUNDLES:
                raise ValueError(f"peer shared directory is limited to {MAX_SHARED_BUNDLES} bundles")
            current_bytes = sum(self._stat_signature(path)[-1] for path in current)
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

    def register_upload(
        self,
        *,
        contribution_id: str,
        agent_id: str,
        expected_parent_id: str,
        body: Any,
        content_length: int,
    ) -> dict[str, Any]:
        if not _is_sha256_id(contribution_id) or not _is_sha256_id(agent_id):
            raise ValueError("contribution or agent ID is malformed")
        if content_length < 5 or content_length > 4 + MAX_MANIFEST_BYTES + MAX_CONTRIBUTION_BYTES:
            raise ValueError("uploaded bundle length is outside the transfer limits")
        staging = Path(tempfile.mkdtemp(prefix=".upload-", dir=self.root))
        try:
            length_prefix = body.read(4)
            if len(length_prefix) != 4:
                raise ValueError("upload is missing its manifest length")
            manifest_length = int.from_bytes(length_prefix, "big")
            if not 1 <= manifest_length <= MAX_MANIFEST_BYTES:
                raise ValueError("uploaded manifest length is outside the transfer limits")
            update_length = content_length - 4 - manifest_length
            if not 1 <= update_length <= MAX_CONTRIBUTION_BYTES:
                raise ValueError("uploaded update length is outside the transfer limits")
            manifest_path = staging / "manifest.json"
            update_path = staging / "update.safetensors"
            with manifest_path.open("wb") as manifest_file:
                remaining = manifest_length
                while remaining:
                    chunk = body.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("upload ended before the manifest was complete")
                    manifest_file.write(chunk)
                    remaining -= len(chunk)
            with update_path.open("wb") as update_file:
                remaining = update_length
                while remaining:
                    chunk = body.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError("upload ended before the model update was complete")
                    update_file.write(chunk)
                    remaining -= len(chunk)
            manifest = _bundle_manifest(staging, verify_delta=True)
            if manifest["contribution_id"] != contribution_id:
                raise ValueError("uploaded content does not match the requested contribution ID")
            if manifest["agent_id"] != agent_id:
                raise ValueError("uploaded contribution is not authored by the authenticated agent")
            if manifest.get("parent_checkpoint_id") != expected_parent_id:
                raise ValueError("uploaded contribution targets a different base checkpoint")
            return self.register(staging)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    @staticmethod
    def _stat_signature(path: Path) -> tuple[int, ...]:
        directory = path.stat()
        manifest = (path / "manifest.json").lstat()
        update = (path / "update.safetensors").lstat()
        if (not stat.S_ISREG(manifest.st_mode) or not stat.S_ISREG(update.st_mode)
                or not 1 <= manifest.st_size <= MAX_MANIFEST_BYTES
                or not 1 <= update.st_size <= MAX_CONTRIBUTION_BYTES):
            raise ValueError("shared bundle files have invalid types or sizes")
        return (
            directory.st_dev, directory.st_ino, directory.st_mtime_ns,
            manifest.st_ino, manifest.st_mtime_ns, manifest.st_size,
            update.st_ino, update.st_mtime_ns, update.st_size,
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
        with self._lock:
            return self._bundles.get(contribution_id)


class PeerRuntime:
    def __init__(
        self,
        *,
        identity_path: str | Path,
        own_agent_id: str,
        own_holochain_agent_pubkey: str,
        trusted_agent_ids: set[str],
        open_network: bool,
        profiles: dict[str, dict[str, Any]],
        store: PeerBundleStore,
        base_checkpoint_id: str,
    ) -> None:
        self.identity = load_identity(identity_path)
        self.own_agent_id = own_agent_id
        self.own_holochain_agent_pubkey = own_holochain_agent_pubkey
        self.trusted_agent_ids = trusted_agent_ids
        self.open_network = open_network
        self.store = store
        self.base_checkpoint_id = base_checkpoint_id
        self._profiles = profiles
        self._profile_lock = threading.Lock()
        self._nonce_lock = threading.Lock()
        self._seen_nonces: dict[tuple[str, str], int] = {}
        self._request_times: dict[str, list[int]] = {}
        self.upload_slots = threading.BoundedSemaphore(MAX_UPLOADS_IN_FLIGHT)

    def update_profiles(self, profiles: dict[str, dict[str, Any]]) -> None:
        with self._profile_lock:
            self._profiles = profiles

    def _take_nonce(self, agent_id: str, nonce: str, now: int) -> bool:
        key = (agent_id, nonce)
        with self._nonce_lock:
            for existing, timestamp in list(self._seen_nonces.items()):
                if now - timestamp > MAX_CLOCK_SKEW_SECONDS:
                    self._seen_nonces.pop(existing, None)
            if key in self._seen_nonces or len(self._seen_nonces) >= MAX_REPLAY_NONCES:
                return False
            recent_requests = [
                timestamp for timestamp in self._request_times.get(agent_id, [])
                if now - timestamp < 60
            ]
            if len(recent_requests) >= MAX_AGENT_REQUESTS_PER_MINUTE:
                return False
            recent_requests.append(now)
            self._request_times[agent_id] = recent_requests
            if len(self._request_times) > MAX_PEER_PROFILES:
                oldest_agent = min(self._request_times, key=lambda agent: self._request_times[agent][-1])
                self._request_times.pop(oldest_agent, None)
            self._seen_nonces[key] = now
            return True

    def authenticate(self, handler: BaseHTTPRequestHandler, path: str, method: str) -> bool:
        agent_id = handler.headers.get("X-Velveteen-Agent", "")
        holochain_agent = handler.headers.get("X-Velveteen-Holochain-Agent", "")
        timestamp = handler.headers.get("X-Velveteen-Timestamp", "")
        nonce = handler.headers.get("X-Velveteen-Nonce", "")
        signature_hex = handler.headers.get("X-Velveteen-Signature", "")
        if not _is_sha256_id(agent_id):
            return False
        if (
            not self.open_network
            and agent_id != self.own_agent_id
            and agent_id not in self.trusted_agent_ids
        ):
            return False
        with self._profile_lock:
            profile = self._profiles.get(agent_id)
        if profile is None or profile["holochain_agent_pubkey"] != holochain_agent:
            return False
        try:
            timestamp_int = int(timestamp)
            if abs(int(time.time()) - timestamp_int) > MAX_CLOCK_SKEW_SECONDS:
                return False
            if not (32 <= len(nonce) <= 64) or any(char not in "0123456789abcdef" for char in nonce):
                return False
            if not _is_hex(signature_hex, 128):
                return False
            public_key = bytes.fromhex(profile["signing_public_key"])
            verify_signature(
                public_key,
                bytes.fromhex(signature_hex),
                _request_bytes(method, path, timestamp, nonce, agent_id, holochain_agent),
            )
        except (ValueError, InvalidSignature):
            return False
        return self._take_nonce(agent_id, nonce, int(time.time()))


class PeerHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 32

    def __init__(self, bind: str, port: int, runtime: PeerRuntime) -> None:
        self.runtime = runtime
        self._request_slots = threading.BoundedSemaphore(MAX_ACTIVE_PEER_REQUESTS)
        super().__init__((bind, port), PeerRequestHandler)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._request_slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._request_slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()

    def get_request(self) -> tuple[Any, Any]:
        request, client_address = super().get_request()
        request.settimeout(PEER_REQUEST_SOCKET_TIMEOUT_SECONDS)
        return request, client_address


class PeerRequestHandler(BaseHTTPRequestHandler):
    server_version = "VelveteenPeer/0.1"
    protocol_version = "HTTP/1.1"

    @property
    def runtime(self) -> PeerRuntime:
        return self.server.runtime  # type: ignore[attr-defined, no-any-return]

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.log_date_time_string()} peer {format % args}", flush=True)

    def _send_json(self, status: int, value: object) -> None:
        body = json.dumps(value, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.query or parsed.fragment or not self.runtime.authenticate(self, parsed.path, "GET"):
            self._send_json(403, {"error": "peer authentication failed"})
            return
        if parsed.path == "/v1/contributions":
            self._send_json(200, {"contributions": self.runtime.store.list()})
            return
        if parsed.path == "/v1/status":
            self._send_json(200, {
                "status": "online",
                "agent_id": self.runtime.own_agent_id,
                "checkpoint_id": self.runtime.base_checkpoint_id,
            })
            return
        prefix = "/v1/contributions/"
        if not parsed.path.startswith(prefix):
            self._send_json(404, {"error": "not found"})
            return
        tail = parsed.path[len(prefix):]
        contribution_id, separator, item = tail.partition("/")
        if not separator or not _is_sha256_id(contribution_id) or item not in {"manifest", "update"}:
            self._send_json(404, {"error": "not found"})
            return
        bundle = self.runtime.store.get(contribution_id)
        if bundle is None:
            self._send_json(404, {"error": "contribution not found"})
            return
        filename = "manifest.json" if item == "manifest" else "update.safetensors"
        path = bundle / filename
        try:
            size = path.stat().st_size
            maximum = MAX_MANIFEST_BYTES if item == "manifest" else MAX_CONTRIBUTION_BYTES
            if size < 1 or size > maximum:
                raise ValueError("shared file exceeds the transfer limit")
            content_type = "application/json" if item == "manifest" else "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            with path.open("rb") as stream:
                shutil.copyfileobj(stream, self.wfile, length=1024 * 1024)
        except (OSError, ValueError):
            self._send_json(500, {"error": "shared contribution is unavailable"})

    def do_POST(self) -> None:
        self.close_connection = True
        parsed = urlsplit(self.path)
        prefix = "/v1/contributions/"
        contribution_id = parsed.path[len(prefix):] if parsed.path.startswith(prefix) else ""
        if (parsed.query or parsed.fragment or not _is_sha256_id(contribution_id)
                or not self.runtime.authenticate(self, parsed.path, "POST")):
            self._send_json(403, {"error": "peer authentication failed"})
            return
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/vnd.velveteen.bundle":
            self._send_json(415, {"error": "unsupported contribution content type"})
            return
        content_length = self.headers.get("Content-Length", "")
        if not content_length.isdecimal() or len(content_length) > 20:
            self._send_json(411, {"error": "content length is required"})
            return
        length = int(content_length)
        if length < 5 or length > 4 + MAX_MANIFEST_BYTES + MAX_CONTRIBUTION_BYTES:
            self._send_json(413, {"error": "uploaded bundle exceeds transfer limits"})
            return
        if not self.runtime.upload_slots.acquire(blocking=False):
            self._send_json(503, {"error": "upload capacity is busy; retry later"})
            return
        try:
            manifest = self.runtime.store.register_upload(
                contribution_id=contribution_id,
                agent_id=self.headers.get("X-Velveteen-Agent", ""),
                expected_parent_id=self.runtime.base_checkpoint_id,
                body=self.rfile,
                content_length=length,
            )
            self._send_json(200, {
                "status": "stored",
                "contribution_id": manifest["contribution_id"],
                "parent_checkpoint_id": manifest["parent_checkpoint_id"],
            })
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": str(exc)[:400]})
        finally:
            self.runtime.upload_slots.release()


def _certificate_fingerprint(certificate_path: str | Path) -> str:
    pem = Path(certificate_path).expanduser().read_text(encoding="ascii")
    der = ssl.PEM_cert_to_DER_cert(pem)
    if isinstance(der, str):
        der = der.encode("latin-1")
    return hashlib.sha256(der).hexdigest()


def _peer_profile(
    *,
    identity_path: str | Path,
    endpoint_url: str,
    certificate_path: str | Path,
    holochain_agent_pubkey: str,
) -> dict[str, Any]:
    return _peer_profile_with_fingerprint(
        identity_path=identity_path,
        endpoint_url=endpoint_url,
        tls_fingerprint=_certificate_fingerprint(certificate_path),
        holochain_agent_pubkey=holochain_agent_pubkey,
    )


def _peer_profile_with_fingerprint(
    *,
    identity_path: str | Path,
    endpoint_url: str,
    tls_fingerprint: str,
    holochain_agent_pubkey: str,
) -> dict[str, Any]:
    _validate_endpoint(endpoint_url)
    if not _is_hex(tls_fingerprint, 64):
        raise ValueError("TLS certificate fingerprint must be 64 lowercase hexadecimal characters")
    identity = load_identity(identity_path)
    public_key = public_key_bytes(identity)
    profile = {
        "schema_version": PEER_SCHEMA,
        "agent_id": agent_id_from_public_key(public_key),
        "signing_public_key": public_key.hex(),
        "holochain_agent_pubkey": holochain_agent_pubkey,
        "endpoint_url": endpoint_url.rstrip("/"),
        "tls_cert_sha256": tls_fingerprint,
        "expires_at_unix_seconds": int(time.time()) + PROFILE_LIFETIME_SECONDS,
    }
    profile["signing_proof"] = identity.sign(
        PROFILE_SIGNATURE_DOMAIN + canonical_json(profile)
    ).hex()
    return profile


def _endpoint_certificate_fingerprint(endpoint_url: str) -> str:
    host, port = _validate_endpoint(endpoint_url)
    context = ssl.create_default_context()
    with socket.create_connection((host, port), timeout=PEER_TIMEOUT_SECONDS) as raw_socket:
        with context.wrap_socket(raw_socket, server_hostname=host) as tls_socket:
            certificate = tls_socket.getpeercert(binary_form=True)
            if not certificate:
                raise ValueError("peer endpoint did not present a TLS certificate")
            return hashlib.sha256(certificate).hexdigest()


def register_peer_identity(
    *,
    identity_path: str | Path,
    endpoint_url: str,
    holochain: HolochainClient,
    tls_fingerprint: str | None = None,
) -> dict[str, Any]:
    fingerprint = tls_fingerprint or _endpoint_certificate_fingerprint(endpoint_url)
    profile = _peer_profile_with_fingerprint(
        identity_path=identity_path,
        endpoint_url=endpoint_url,
        tls_fingerprint=fingerprint,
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
        "endpoint_url": profile["endpoint_url"],
        "tls_cert_sha256": profile["tls_cert_sha256"],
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
        "endpoint_url": profile["endpoint_url"],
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


def publish_contribution_bundle(
    *,
    bundle_dir: str | Path,
    base_run: str | Path,
    identity_path: str | Path,
    share_dir: str | Path,
    holochain: HolochainClient,
    max_update_norm: float = 10.0,
    upload_to_hub: bool = False,
) -> dict[str, Any]:
    manifest = _bundle_manifest(Path(bundle_dir), verify_delta=True)
    base_metadata, tokenizer, base_state = _load_base_state(base_run)
    if manifest["parent_checkpoint_id"] != base_metadata["checkpoint_id"]:
        raise ValueError("contribution bundle was trained from a different base checkpoint")
    own_identity = load_identity(identity_path)
    own_id = agent_id_from_public_key(public_key_bytes(own_identity))
    if manifest["agent_id"] != own_id or manifest["public_key"] != public_key_bytes(own_identity).hex():
        raise ValueError("contribution bundle is not signed by this local agent identity")
    model_config = ModelConfig.from_dict(base_metadata["model_config"])
    load_and_verify_contribution(
        Path(bundle_dir),
        expected_parent_id=base_metadata["checkpoint_id"],
        expected_model_config_hash=sha256_bytes(canonical_json(model_config.to_dict())),
        expected_architecture_version=model_config.architecture_version,
        expected_tokenizer_id=tokenizer.tokenizer_id,
        expected_context_length=model_config.context_length,
        base_state=base_state,
        max_update_norm=max_update_norm,
    )
    profile_records = holochain.list_peer_profiles()
    profiles = _profile_map(profile_records)
    own_profile = profiles.get(own_id)
    if (own_profile is None
            or own_profile["signing_public_key"] != manifest["public_key"]
            or own_profile["holochain_agent_pubkey"] != holochain.local_agent_pubkey()):
        raise ValueError("register this Ed25519 key in the Holochain peer profile before publishing contributions")
    store = PeerBundleStore(share_dir)
    store.register(bundle_dir)
    if upload_to_hub:
        _https_post_bundle(
            profile=own_profile,
            own_profile=own_profile,
            identity=own_identity,
            contribution_id=manifest["contribution_id"],
            bundle_dir=Path(bundle_dir),
        )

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
                raise ValueError("published dataset provenance conflicts with the contribution manifest")
            matching_dataset = record
            break
    if matching_dataset is None:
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
    holochain_entry = {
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
    }
    existing = holochain.list_contributions(manifest["parent_checkpoint_id"])
    for record in existing:
        entry = record.get("contribution") if isinstance(record, dict) else None
        if isinstance(entry, dict) and entry.get("contribution_id") == manifest["contribution_id"]:
            return {
                "contribution_id": manifest["contribution_id"],
                "action_hash": record.get("action_hash"),
                "shared_dir": str(store.root),
                "uploaded_to_hub": upload_to_hub,
                "already_published": True,
            }
    published = holochain.publish_contribution(holochain_entry, dataset_action_hash)
    return {
        "contribution_id": manifest["contribution_id"],
        "action_hash": published["action_hash"],
        "shared_dir": str(store.root),
        "uploaded_to_hub": upload_to_hub,
        "already_published": False,
    }


def _https_post_bundle(
    *,
    profile: dict[str, Any],
    own_profile: dict[str, Any],
    identity: Any,
    contribution_id: str,
    bundle_dir: Path,
    timeout_seconds: float = PEER_TIMEOUT_SECONDS,
) -> None:
    manifest_path = bundle_dir / "manifest.json"
    update_path = bundle_dir / "update.safetensors"
    manifest_size = manifest_path.stat().st_size
    update_size = update_path.stat().st_size
    if not 1 <= manifest_size <= MAX_MANIFEST_BYTES or not 1 <= update_size <= MAX_CONTRIBUTION_BYTES:
        raise ValueError("contribution bundle exceeds the upload transfer limits")
    body_length = 4 + manifest_size + update_size
    if body_length > 4 + MAX_MANIFEST_BYTES + MAX_CONTRIBUTION_BYTES:
        raise ValueError("contribution bundle exceeds the upload transfer limits")
    path = f"/v1/contributions/{contribution_id}"
    host, port = _validate_endpoint(profile["endpoint_url"])
    context = ssl._create_unverified_context()
    connection = http.client.HTTPSConnection(host, port, timeout=timeout_seconds, context=context)
    try:
        connection.connect()
        if connection.sock is None:
            raise ConnectionError("peer TLS connection has no socket")
        certificate = connection.sock.getpeercert(binary_form=True)
        fingerprint = hashlib.sha256(certificate).hexdigest()
        if fingerprint != profile["tls_cert_sha256"]:
            raise ValueError("peer TLS certificate does not match its Holochain-published fingerprint")
        timestamp = str(int(time.time()))
        nonce = secrets.token_hex(24)
        agent_id = own_profile["agent_id"]
        holochain_agent_pubkey = own_profile["holochain_agent_pubkey"]
        signature = identity.sign(_request_bytes(
            "POST", path, timestamp, nonce, agent_id, holochain_agent_pubkey,
        )).hex()
        connection.putrequest("POST", path, skip_host=True, skip_accept_encoding=True)
        connection.putheader("Host", f"{host}:{port}")
        connection.putheader("Content-Type", "application/vnd.velveteen.bundle")
        connection.putheader("Content-Length", str(body_length))
        connection.putheader("Connection", "close")
        connection.putheader("X-Velveteen-Agent", agent_id)
        connection.putheader("X-Velveteen-Holochain-Agent", holochain_agent_pubkey)
        connection.putheader("X-Velveteen-Timestamp", timestamp)
        connection.putheader("X-Velveteen-Nonce", nonce)
        connection.putheader("X-Velveteen-Signature", signature)
        connection.endheaders()
        connection.send(manifest_size.to_bytes(4, "big"))
        with manifest_path.open("rb") as manifest_stream:
            connection.send(manifest_stream.read())
        with update_path.open("rb") as update_stream:
            for chunk in iter(lambda: update_stream.read(1024 * 1024), b""):
                connection.send(chunk)
        response = connection.getresponse()
        raw_response = response.read(4_096)
        if response.status != 200:
            if response.status == 403:
                raise ConnectionError(
                    "peer upload was rejected. Wait for your Holochain profile to propagate and confirm that the shared peer is running open-network mode."
                )
            raise ConnectionError(f"peer upload returned HTTP {response.status}")
        try:
            result = json.loads(raw_response.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("peer upload returned malformed JSON") from exc
        if not isinstance(result, dict) or result.get("contribution_id") != contribution_id:
            raise ValueError("peer upload did not confirm the requested contribution")
    finally:
        connection.close()


def _https_get(
    *,
    profile: dict[str, Any],
    own_profile: dict[str, Any],
    identity: Any,
    path: str,
    maximum_bytes: int,
    timeout_seconds: float = PEER_TIMEOUT_SECONDS,
) -> bytes:
    host, port = _validate_endpoint(profile["endpoint_url"])
    context = ssl._create_unverified_context()
    connection = http.client.HTTPSConnection(host, port, timeout=timeout_seconds, context=context)
    try:
        connection.connect()
        if connection.sock is None:
            raise ConnectionError("peer TLS connection has no socket")
        certificate = connection.sock.getpeercert(binary_form=True)
        fingerprint = hashlib.sha256(certificate).hexdigest()
        if fingerprint != profile["tls_cert_sha256"]:
            raise ValueError("peer TLS certificate does not match its Holochain-published fingerprint")
        timestamp = str(int(time.time()))
        nonce = secrets.token_hex(24)
        agent_id = own_profile["agent_id"]
        holochain_agent_pubkey = own_profile["holochain_agent_pubkey"]
        signature = identity.sign(_request_bytes(
            "GET", path, timestamp, nonce, agent_id, holochain_agent_pubkey,
        )).hex()
        connection.request("GET", path, headers={
            "X-Velveteen-Agent": agent_id,
            "X-Velveteen-Holochain-Agent": holochain_agent_pubkey,
            "X-Velveteen-Timestamp": timestamp,
            "X-Velveteen-Nonce": nonce,
            "X-Velveteen-Signature": signature,
            "Accept": "application/json, application/octet-stream",
            "Connection": "close",
        })
        response = connection.getresponse()
        if response.status != 200:
            response.read(4_096)
            raise ConnectionError(f"peer returned HTTP {response.status}")
        length = response.getheader("Content-Length")
        if length is None or not length.isdecimal() or int(length) > maximum_bytes:
            raise ValueError("peer response has an invalid or oversized Content-Length")
        body = response.read(maximum_bytes + 1)
        if len(body) != int(length) or len(body) > maximum_bytes:
            raise ValueError("peer response length does not match its Content-Length")
        return body
    finally:
        connection.close()


def _peer_is_connected(
    *,
    agent_id: str,
    profile: dict[str, Any],
    own_profile: dict[str, Any],
    identity: Any,
    checkpoint_id: str,
) -> bool:
    try:
        raw = _https_get(
            profile=profile,
            own_profile=own_profile,
            identity=identity,
            path="/v1/status",
            maximum_bytes=4_096,
            timeout_seconds=2.0,
        )
        status = json.loads(raw.decode("utf-8"))
        return (
            isinstance(status, dict)
            and status.get("status") == "online"
            and status.get("agent_id") == agent_id
            and status.get("checkpoint_id") == checkpoint_id
        )
    except Exception:
        return False


def _connected_agents(
    *,
    profiles: dict[str, dict[str, Any]],
    trusted_agent_ids: set[str],
    own_agent_id: str,
    own_profile: dict[str, Any],
    identity: Any,
    checkpoint_id: str,
    open_network: bool = False,
) -> set[str]:
    allowed_agent_ids = set(profiles) if open_network else trusted_agent_ids
    candidates = [
        (agent_id, profiles[agent_id])
        for agent_id in sorted(allowed_agent_ids)
        if agent_id != own_agent_id and agent_id in profiles
    ]
    if not candidates:
        return set()
    connected: set[str] = set()
    with ThreadPoolExecutor(max_workers=min(32, len(candidates))) as pool:
        futures = {
            pool.submit(
                _peer_is_connected,
                agent_id=agent_id,
                profile=profile,
                own_profile=own_profile,
                identity=identity,
                checkpoint_id=checkpoint_id,
            ): agent_id
            for agent_id, profile in candidates
        }
        for future in as_completed(futures):
            if future.result():
                connected.add(futures[future])
    return connected


def _write_network_status(
    status_file: str | Path,
    *,
    checkpoint_id: str,
    connected_nodes: int,
    poll_interval: int,
    online: bool = True,
) -> None:
    path = Path(status_file).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("network status path must not be a symbolic link")
    now = int(time.time())
    payload = {
        "schema_version": 1,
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
        if bundle.name.startswith(".peer-download-") or bundle.is_symlink() or not bundle.is_dir():
            continue
        bundle_count += 1
        for item in bundle.iterdir():
            info = item.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"incoming bundle contains a non-regular file: {item.name}")
            total_bytes += info.st_size
    return bundle_count, total_bytes


def sync_contributions(
    *,
    base_run: str | Path,
    identity_path: str | Path,
    output_dir: str | Path,
    trusted_agent_ids: set[str],
    holochain: HolochainClient,
    max_update_norm: float = 10.0,
    open_network: bool = False,
) -> dict[str, Any]:
    if open_network and trusted_agent_ids:
        raise ValueError("--open-network cannot be combined with --trusted-agent")
    if not open_network and not trusted_agent_ids:
        raise ValueError("provide --trusted-agent or enable --open-network")
    for agent_id in trusted_agent_ids:
        if not _is_sha256_id(agent_id):
            raise ValueError(f"invalid trusted agent ID: {agent_id}")
    base_metadata, tokenizer, base_state = _load_base_state(base_run)
    base_id = base_metadata["checkpoint_id"]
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
    records = holochain.list_contributions(base_id)
    downloaded: list[str] = []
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
        if profile is None or profile["holochain_agent_pubkey"] != record.get("holochain_agent_pubkey"):
            rejected.append({"contribution_id": contribution_id, "reason": "Holochain author has no matching signed peer profile"})
            continue
        destination = output / contribution_id[7:]
        if destination.exists():
            skipped.append(contribution_id)
            continue
        remaining_bytes = MAX_INCOMING_BYTES - incoming_bytes
        if (len(downloaded) >= MAX_DOWNLOADS_PER_SYNC
                or incoming_bundle_count >= MAX_INCOMING_BUNDLES
                or remaining_bytes <= MAX_MANIFEST_BYTES):
            limited = True
            break
        staging = Path(tempfile.mkdtemp(prefix=".peer-download-", dir=output))
        try:
            prefix = f"/v1/contributions/{contribution_id}"
            manifest_bytes = _https_get(
                profile=profile, own_profile=own_profile, identity=own_identity,
                path=f"{prefix}/manifest", maximum_bytes=MAX_MANIFEST_BYTES,
            )
            update_bytes = _https_get(
                profile=profile, own_profile=own_profile, identity=own_identity,
                path=f"{prefix}/update",
                maximum_bytes=min(MAX_CONTRIBUTION_BYTES, remaining_bytes - MAX_MANIFEST_BYTES),
            )
            (staging / "manifest.json").write_bytes(manifest_bytes)
            (staging / "update.safetensors").write_bytes(update_bytes)
            downloaded_manifest = _bundle_manifest(staging, verify_delta=True)
            _check_holochain_contribution(record, downloaded_manifest, profile)
            load_and_verify_contribution(
                staging,
                expected_parent_id=base_id,
                expected_model_config_hash=sha256_bytes(canonical_json(base_metadata["model_config"])),
                expected_architecture_version=ModelConfig.from_dict(base_metadata["model_config"]).architecture_version,
                expected_tokenizer_id=tokenizer.tokenizer_id,
                expected_context_length=ModelConfig.from_dict(base_metadata["model_config"]).context_length,
                base_state=base_state,
                max_update_norm=max_update_norm,
            )
            os.rename(staging, destination)
            downloaded.append(contribution_id)
            incoming_bundle_count += 1
            incoming_bytes += len(manifest_bytes) + len(update_bytes)
        except Exception as exc:
            shutil.rmtree(staging, ignore_errors=True)
            rejected.append({"contribution_id": contribution_id, "reason": str(exc)[:400]})
    return {
        "parent_checkpoint_id": base_id,
        "downloaded": downloaded,
        "skipped": skipped,
        "rejected": rejected,
        "limited": limited,
        "output_dir": str(output),
    }


def run_peer_node(
    *,
    bind: str,
    port: int,
    advertise_url: str,
    tls_certificate: str | Path,
    tls_private_key: str | Path,
    identity_path: str | Path,
    base_run: str | Path,
    shared_dir: str | Path,
    incoming_dir: str | Path,
    network_status_file: str | Path = "artifacts/peer-node/network-status.json",
    trusted_agent_ids: set[str],
    holochain: HolochainClient,
    open_network: bool = False,
    poll_interval: int = 60,
    max_update_norm: float = 10.0,
) -> None:
    if not 15 <= poll_interval <= 3_600:
        raise ValueError("peer poll interval must be between 15 and 3600 seconds")
    if len(trusted_agent_ids) > MAX_PEER_PROFILES:
        raise ValueError(f"peer trust allowlist exceeds {MAX_PEER_PROFILES} agents")
    if open_network and trusted_agent_ids:
        raise ValueError("--open-network cannot be combined with --trusted-agent")
    for agent_id in trusted_agent_ids:
        if not _is_sha256_id(agent_id):
            raise ValueError(f"invalid trusted agent ID: {agent_id}")
    _, port_from_url = _validate_endpoint(advertise_url)
    if port_from_url != port:
        raise ValueError("peer HTTPS endpoint port must match --port")
    certificate = Path(tls_certificate).expanduser()
    private_key = Path(tls_private_key).expanduser()
    identity = load_identity(identity_path)
    own_agent_id = agent_id_from_public_key(public_key_bytes(identity))
    own_holochain_agent = holochain.local_agent_pubkey()
    _, base_metadata = read_checkpoint_metadata(base_run)
    base_checkpoint_id = base_metadata.get("checkpoint_id")
    if not _is_sha256_id(base_checkpoint_id):
        raise ValueError("base checkpoint metadata contains an invalid checkpoint ID")
    own_profile_value = _peer_profile(
        identity_path=identity_path,
        endpoint_url=advertise_url,
        certificate_path=certificate,
        holochain_agent_pubkey=own_holochain_agent,
    )
    records = holochain.list_peer_profiles()
    existing_authors = {
        verified["holochain_agent_pubkey"]
        for record in records
        if isinstance(record, dict)
        and (verified := _verified_profile_record(record)) is not None
        and verified["agent_id"] == own_agent_id
    }
    if existing_authors - {own_holochain_agent}:
        raise ValueError("this Ed25519 identity is already bound to another Holochain agent")
    profiles = _profile_map(records)
    registered_self = profiles.get(own_agent_id)
    refresh_margin = PROFILE_LIFETIME_SECONDS // 2
    profile_is_current = (
        registered_self is not None
        and registered_self["holochain_agent_pubkey"] == own_holochain_agent
        and registered_self["signing_public_key"] == own_profile_value["signing_public_key"]
        and registered_self["endpoint_url"] == own_profile_value["endpoint_url"]
        and registered_self["tls_cert_sha256"] == own_profile_value["tls_cert_sha256"]
        and registered_self["expires_at_unix_seconds"] > int(time.time()) + refresh_margin
    )
    store = PeerBundleStore(shared_dir)
    runtime = PeerRuntime(
        identity_path=identity_path,
        own_agent_id=own_agent_id,
        own_holochain_agent_pubkey=own_holochain_agent,
        trusted_agent_ids=trusted_agent_ids,
        open_network=open_network,
        profiles=profiles,
        store=store,
        base_checkpoint_id=base_checkpoint_id,
    )
    server = PeerHTTPServer(bind, port, runtime)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(str(certificate), str(private_key))
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    try:
        if profile_is_current:
            own_binding = registered_self
            active_own_profile = registered_self
        else:
            own_binding = holochain.publish_peer_profile(own_profile_value)
            active_own_profile = {
                **own_profile_value,
                "holochain_agent_pubkey": own_holochain_agent,
                "action_hash": own_binding.get("action_hash") if isinstance(own_binding, dict) else None,
            }
        if not isinstance(own_binding, dict) or not isinstance(own_binding.get("action_hash"), str):
            raise RuntimeError("Holochain did not publish or locate this peer profile")
        # Keep our freshly published binding locally available while the DHT record propagates.
        profiles[own_agent_id] = active_own_profile
        runtime.update_profiles(profiles)
        connected = _connected_agents(
            profiles=profiles,
            trusted_agent_ids=trusted_agent_ids,
            own_agent_id=own_agent_id,
            own_profile=active_own_profile,
            identity=identity,
            checkpoint_id=base_checkpoint_id,
            open_network=open_network,
        )
        _write_network_status(
            network_status_file,
            checkpoint_id=base_checkpoint_id,
            connected_nodes=1 + len(connected),
            poll_interval=poll_interval,
        )
    except Exception:
        server.server_close()
        raise
    print(
        json.dumps({
            "status": "peer_online",
            "agent_id": own_agent_id,
            "holochain_agent_pubkey": own_holochain_agent,
            "advertise_url": advertise_url.rstrip("/"),
            "shared_dir": str(store.root),
        }),
        flush=True,
    )

    stop = threading.Event()

    def sync_loop() -> None:
        last_profile_refresh = time.monotonic()
        while not stop.wait(poll_interval):
            try:
                profiles_now = _profile_map(holochain.list_peer_profiles())
                profiles_now[own_agent_id] = profiles[own_agent_id]
                runtime.update_profiles(profiles_now)
                connected = _connected_agents(
                    profiles=profiles_now,
                    trusted_agent_ids=trusted_agent_ids,
                    own_agent_id=own_agent_id,
                    own_profile=profiles[own_agent_id],
                    identity=identity,
                    checkpoint_id=base_checkpoint_id,
                    open_network=open_network,
                )
                _write_network_status(
                    network_status_file,
                    checkpoint_id=base_checkpoint_id,
                    connected_nodes=1 + len(connected),
                    poll_interval=poll_interval,
                )
                store.refresh()
                if open_network or trusted_agent_ids:
                    sync_result = sync_contributions(
                        base_run=base_run,
                        identity_path=identity_path,
                        output_dir=incoming_dir,
                        trusted_agent_ids=trusted_agent_ids,
                        holochain=holochain,
                        max_update_norm=max_update_norm,
                        open_network=open_network,
                    )
                    if sync_result["downloaded"] or sync_result["rejected"] or sync_result["limited"]:
                        print(json.dumps({"status": "peer_sync", **sync_result}, ensure_ascii=False), flush=True)
                if time.monotonic() - last_profile_refresh >= PROFILE_LIFETIME_SECONDS // 2:
                    own_profile_value = _peer_profile(
                        identity_path=identity_path,
                        endpoint_url=advertise_url,
                        certificate_path=certificate,
                        holochain_agent_pubkey=own_holochain_agent,
                    )
                    renewed = holochain.publish_peer_profile(own_profile_value)
                    if not isinstance(renewed, dict) or not isinstance(renewed.get("action_hash"), str):
                        raise RuntimeError("Holochain did not renew the local peer profile")
                    own_profile = {
                        **own_profile_value,
                        "holochain_agent_pubkey": own_holochain_agent,
                        "action_hash": renewed["action_hash"],
                    }
                    profiles_now[own_agent_id] = own_profile
                    profiles[own_agent_id] = own_profile
                    runtime.update_profiles(profiles_now)
                    last_profile_refresh = time.monotonic()
            except Exception as exc:
                print(f"Peer sync cycle failed: {exc}", flush=True)

    worker = threading.Thread(target=sync_loop, name="velveteen-peer-sync", daemon=True)
    worker.start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("Stopping Velveteen peer service", flush=True)
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)
        _write_network_status(
            network_status_file,
            checkpoint_id=base_checkpoint_id,
            connected_nodes=0,
            poll_interval=poll_interval,
            online=False,
        )
