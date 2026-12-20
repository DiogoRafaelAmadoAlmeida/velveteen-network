from __future__ import annotations

import base64
import json
import os
import selectors
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any


def _bridge_script() -> Path:
    root = Path(__file__).resolve().parents[2]
    script = root / "holochain" / "client" / "bridge.mjs"
    package = script.parent / "node_modules" / "@holochain" / "client" / "package.json"
    if not script.is_file() or not package.is_file():
        raise RuntimeError(
            "Holochain peer support needs Node.js dependencies. Run "
            "npm ci --prefix holochain/client from the project checkout."
        )
    return script


def read_secret_file(path: str | Path) -> str:
    target = Path(path).expanduser()
    info = target.lstat()
    if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("Holochain app token file must be a regular file with mode 600")
    try:
        token = target.read_text(encoding="ascii").strip()
        decoded = base64.b64decode(token, validate=True)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("Holochain app token file must contain a base64 token") from exc
    if not decoded or len(decoded) > 4_096:
        raise ValueError("Holochain app token has an invalid size")
    return token


def write_secret_file(path: str | Path, secret: str) -> None:
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(target, flags, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as stream:
            stream.write(secret + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        target.unlink(missing_ok=True)
        raise


def call_holochain(payload: dict[str, Any], *, timeout: float = 45.0) -> Any:
    script = _bridge_script()
    try:
        result = subprocess.run(
            ["node", str(script)],
            input=json.dumps(payload, separators=(",", ":")),
            text=True,
            capture_output=True,
            cwd=script.parent,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Node.js is required for Holochain peer support") from exc
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Holochain app request timed out") from exc
    if result.returncode != 0:
        detail = result.stderr.strip().splitlines() or ["Holochain request failed"]
        raise RuntimeError(detail[0][:400])
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Holochain bridge returned malformed JSON") from exc


def issue_app_token(
    *,
    admin_url: str,
    app_id: str,
    output_path: str | Path,
    expiry_seconds: int = 31_536_000,
    replace: bool = False,
    app_port: int | None = None,
) -> dict[str, str]:
    target = Path(output_path).expanduser()
    try:
        info = target.lstat()
    except FileNotFoundError:
        pass
    else:
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Token path must be a regular file: {target}")
        if not replace:
            raise ValueError(f"Token file already exists: {target}. Reuse it or pass --replace to renew it.")
    if app_port is not None and not 1 <= app_port <= 65535:
        raise ValueError("App interface port must be between 1 and 65535")
    if not 60 <= expiry_seconds <= 31_536_000:
        raise ValueError("app token expiry must be between 60 seconds and one year")
    result = call_holochain({
        "operation": "issue-token",
        "admin_url": admin_url,
        "app_id": app_id,
        "expiry_seconds": expiry_seconds,
        "app_port": app_port,
    })
    token = result.get("token_base64") if isinstance(result, dict) else None
    if not isinstance(token, str):
        raise RuntimeError("Holochain did not return an app authentication token")
    if replace:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".velveteen-token-", dir=target.parent) as directory:
            staged = Path(directory) / "token"
            write_secret_file(staged, token)
            os.replace(staged, target)
    else:
        try:
            write_secret_file(target, token)
        except FileExistsError as exc:
            raise ValueError(f"Token file already exists: {target}. Reuse it or pass --replace to renew it.") from exc
    return {"token_file": str(Path(output_path).expanduser()), "expires_in_seconds": str(expiry_seconds)}


class _PeerSession:
    """One bounded, serialized bridge for a running peer. Never replay a failed request."""

    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.token = None

    def _stop(self):
        process, self.process, self.token = self.process, None, None
        if process is not None:
            process.kill()
            process.wait()
            process.stdin.close()
            process.stdout.close()

    def close(self):
        with self.lock:
            self._stop()

    def request(self, config, request, timeout=45):
        with self.lock:
            try:
                data = b""
                if self.token != config["app_token"] or self.process is None or self.process.poll() is not None:
                    self._stop()
                    script = _bridge_script()
                    self.process = subprocess.Popen(
                        ["node", str(script), "--session"], cwd=script.parent,
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                    )
                    self.token = config["app_token"]
                    data = json.dumps(config).encode() + b"\n"
                data += json.dumps(request, separators=(",", ":")).encode() + b"\n"
                writer, reader = self.process.stdin, self.process.stdout
                os.set_blocking(writer.fileno(), False)
                end = time.monotonic() + timeout
                response = bytearray()
                with selectors.DefaultSelector() as selector:
                    selector.register(writer, selectors.EVENT_WRITE)
                    while not response.endswith(b"\n"):
                        remaining = end - time.monotonic()
                        if remaining <= 0 or not selector.select(remaining):
                            raise TimeoutError("Holochain session request timed out")
                        if data:
                            data = data[os.write(writer.fileno(), data):]
                            if not data:
                                selector.unregister(writer)
                                selector.register(reader, selectors.EVENT_READ)
                        else:
                            block = os.read(reader.fileno(), 65536)
                            if not block or len(response) + len(block) > 64 * 1024**2:
                                raise RuntimeError("Holochain session closed or exceeded response limit")
                            response.extend(block)
                reply = json.loads(response)
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]
            except BaseException:
                self._stop()
                raise


def read_index(client, operation, **payload):
    """Retry idempotent Holochain reads on routing failures or a cold profile session."""
    if operation not in {"list-peer-profiles", "list-generation-votes", "profiles-by-id", "discovery-page-v1"}:
        raise ValueError("not a retryable Holochain index read")
    for attempt in range(3):
        try:
            return client.call(operation, **payload)
        except TimeoutError:
            # The keyed profile session is read-only and has already been
            # discarded. A cold signer on a busy host can miss its first
            # deadline. Never repeat a publication or reuse an old reply.
            if operation != "profiles-by-id" or attempt == 2:
                raise
            time.sleep(2 ** attempt)
        except RuntimeError as exc:
            transient = ("iroh connect timed out", "iroh send skipped: peer is marked unresponsive")
            if attempt == 2 or not any(reason in str(exc) for reason in transient):
                raise
            time.sleep(2 ** attempt)


class HolochainClient:
    def __init__(
        self,
        *,
        admin_url: str,
        app_url: str,
        token_file: str | Path,
        role_name: str = "velveteen",
        checkpoint_sync: bool = False,
        discovery_session: bool = False,
        contribution_session: bool = False,
    ) -> None:
        self.admin_url = admin_url
        self.app_url = app_url
        self.token_path = Path(token_file).expanduser()
        read_secret_file(self.token_path)
        suffix = ".checkpoint-signing.token" if checkpoint_sync else ".signing.token"
        self.signing_credentials_path = self.token_path.resolve().with_suffix(suffix)
        self.role_name = role_name
        self.session = _PeerSession() if checkpoint_sync else None
        self.discovery_session = _PeerSession() if discovery_session else None
        # The keyed profile grant is read-only. Keep its signer and socket
        # separate from both discovery writes and the synchronization session.
        self.profile_session = _PeerSession() if discovery_session else None
        self.contribution_session = _PeerSession() if contribution_session else None
        self.discovery_snapshots = {}
        self.education_app_id = None
        self.transfer_rate = None

    def configure_education(self, app_id, rate):
        from urllib.parse import urlparse
        if app_id:
            for endpoint in (self.admin_url, self.app_url):
                url = urlparse(endpoint)
                if (url.scheme != "ws" or url.hostname not in {"127.0.0.1", "::1"} or not url.port
                        or url.username or url.password):
                    raise ValueError("educational token renewal requires local WebSocket ports")
            self.education_app_id = app_id
            self.education_port = urlparse(self.app_url).port
        # The inbox allows up to two concurrent outgoing contribution streams.
        self.transfer_rate = rate // 2

    @property
    def app_token(self) -> str:
        # Tokens are replaced atomically by the dashboard after a conductor restart.
        return read_secret_file(self.token_path)

    def call(self, operation: str, **payload: Any) -> Any:
        try:
            return self._request(operation, payload)
        except RuntimeError as error:
            if not self.education_app_id or "InvalidTokenError" not in str(error):
                raise
            # Reissue only for the explicitly selected enabled app. Never retry a write here.
            issue_app_token(admin_url=self.admin_url, app_id=self.education_app_id,
                            output_path=self.token_path, app_port=self.education_port, replace=True)
            raise RuntimeError("Local app token renewed. Rechecking network state.") from error

    def send_checkpoint_message(self, remote_agent_pubkey: str, message: dict[str, Any], *, timeout: float) -> None:
        """Bound each private checkpoint send so a failed route releases the session for a replica."""
        if self.session is None or not 0 < timeout <= 45:
            raise ValueError("checkpoint sends require a synchronization session and a bounded deadline")
        self._request("checkpoint-message", {"remote_agent_pubkey": remote_agent_pubkey, "message": message},
                      timeout=timeout)

    def _request(self, operation, payload, *, timeout=None):
        config = {
            "admin_url": self.admin_url,
            "app_url": self.app_url,
            "app_token": self.app_token,
            "signing_credentials_file": str(self.signing_credentials_path),
            "role_name": self.role_name,
        }
        if operation in {"discovery-page-v1", "discovery-publish-v1", "keyed-profile-v1"}:
            config["signing_credentials_file"] = str(self.signing_credentials_path.with_suffix(".sharded-v1.token"))
        if operation == "profiles-by-id":
            # Never widen or replace a signing grant of an existing installation.
            config["signing_credentials_file"] = str(self.signing_credentials_path.with_suffix(".profiles-v1.token"))
        request = {"operation": operation, **payload}
        if operation == "evolution-generation-v1":
            # An optional status announcement must give way to ordinary transfers.
            return call_holochain({**config, **request}, timeout=6)
        if self.contribution_session and operation in {
            "local-agent", "list-peer-profiles", "list-datasets", "publish-dataset",
            "list-contributions", "publish-contribution",
        }:
            return self.contribution_session.request({**config, "operation": "contribution-session-v1"}, request)
        if self.profile_session and operation == "profiles-by-id":
            return self.profile_session.request({**config, "operation": "profiles-by-id"}, request)
        if self.discovery_session and operation in {"discovery-page-v1", "discovery-publish-v1", "keyed-profile-v1"}:
            return self.discovery_session.request({**config, "operation": "discovery-page-v1"}, request)
        if self.session and operation in {"generation-page", "list-generation-votes", "list-peer-profiles",
                                         "list-contributions", "checkpoint-message", "publish-generation-vote"}:
            if timeout is not None:
                return self.session.request(config, request, timeout=timeout)
            return self.session.request(config, request)
        return call_holochain({**config, **request})

    def close(self):
        if self.contribution_session:
            self.contribution_session.close()
        if self.session:
            self.session.close()
        if self.discovery_session:
            self.discovery_session.close()
        if self.profile_session:
            self.profile_session.close()

    def probe_peers(self, peers: list[str]) -> list[bool]:
        result = self.call("probe-peers", peers=peers)
        if not isinstance(result, list) or len(result) != len(peers) or any(type(v) is not bool for v in result):
            raise RuntimeError("Holochain returned an invalid peer presence batch")
        return result

    def generation_page(self, parents: list[str], *, follow: bool):
        return self.call("generation-page", parents=parents, follow=follow)

    def list_peer_profiles(self) -> list[dict[str, Any]]:
        records = read_index(self, "list-peer-profiles")
        if not isinstance(records, list):
            raise RuntimeError("Holochain returned an invalid peer profile list")
        return records

    def local_agent_pubkey(self) -> str:
        result = self.call("local-agent")
        if not isinstance(result, dict) or not isinstance(result.get("agent_pub_key"), str):
            raise RuntimeError("Holochain did not return this app's agent public key")
        return result["agent_pub_key"]

    def publish_peer_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        result = self.call("publish-peer-profile", profile=profile)
        if not isinstance(result, dict) or not isinstance(result.get("action_hash"), str):
            raise RuntimeError("Holochain did not publish the peer profile")
        return result

    def list_datasets(self, dataset_id: str) -> list[dict[str, Any]]:
        records = self.call("list-datasets", dataset_id=dataset_id)
        if not isinstance(records, list):
            raise RuntimeError("Holochain returned an invalid dataset record list")
        return records

    def publish_dataset(self, dataset: dict[str, Any]) -> dict[str, Any]:
        result = self.call("publish-dataset", dataset=dataset)
        if not isinstance(result, dict) or not isinstance(result.get("action_hash"), str):
            raise RuntimeError("Holochain did not publish dataset provenance")
        return result

    def list_contributions(self, parent_checkpoint_id: str) -> list[dict[str, Any]]:
        records = self.call("list-contributions", parent_checkpoint_id=parent_checkpoint_id)
        if not isinstance(records, list):
            raise RuntimeError("Holochain returned an invalid contribution list")
        return records

    def publish_contribution(
        self,
        contribution: dict[str, Any],
        dataset_action_hash: str,
    ) -> dict[str, Any]:
        result = self.call(
            "publish-contribution",
            contribution=contribution,
            dataset_action_hash=dataset_action_hash,
        )
        if not isinstance(result, dict) or not isinstance(result.get("action_hash"), str):
            raise RuntimeError("Holochain did not publish the contribution metadata")
        return result

    def push_contribution_transfer(
        self,
        *,
        remote_agent_pubkey: str,
        bundle_dir: str | Path,
        contribution_id: str,
    ) -> dict[str, Any]:
        root = Path(bundle_dir).expanduser().resolve()
        result = call_holochain({
            "operation": "push-contribution-transfer",
            "bytes_per_second": self.transfer_rate,
            "admin_url": self.admin_url,
            "app_url": self.app_url,
            "app_token": self.app_token,
            "signing_credentials_file": str(self.signing_credentials_path),
            "role_name": self.role_name,
            "manifest_path": str(root / "manifest.json"),
            "update_path": str(root / "update.safetensors"),
            "remote_agent_pubkey": remote_agent_pubkey,
            "contribution_id": contribution_id,
        }, timeout=900.0 + (128 * 1024**2 / self.transfer_rate if self.transfer_rate else 0))
        if not isinstance(result, dict) or result.get("contribution_id") != contribution_id:
            raise RuntimeError("Holochain did not complete the peer transfer")
        return result

    def retry_contribution_transfer_ack(
        self,
        *,
        remote_agent_pubkey: str,
        bundle_dir: str | Path,
        contribution_id: str,
    ) -> dict[str, Any]:
        root = Path(bundle_dir).expanduser().resolve()
        result = call_holochain({
            "operation": "retry-contribution-transfer-ack",
            "admin_url": self.admin_url,
            "app_url": self.app_url,
            "app_token": self.app_token,
            "signing_credentials_file": str(self.signing_credentials_path),
            "role_name": self.role_name,
            "manifest_path": str(root / "manifest.json"),
            "remote_agent_pubkey": remote_agent_pubkey,
            "contribution_id": contribution_id,
        }, timeout=60.0)
        if not isinstance(result, dict) or result.get("contribution_id") != contribution_id:
            raise RuntimeError("Holochain did not retry the contribution acknowledgement signal")
        return result

    def request_contribution_transfer(self, remote_agent_pubkey: str, contribution_id: str) -> None:
        self.call(
            "request-contribution-transfer",
            remote_agent_pubkey=remote_agent_pubkey,
            contribution_id=contribution_id,
        )

    def acknowledge_contribution_transfer(self, remote_agent_pubkey: str, contribution_id: str) -> None:
        self.call(
            "ack-contribution-transfer",
            remote_agent_pubkey=remote_agent_pubkey,
            contribution_id=contribution_id,
        )

    def start_transfer_signal_listener(self) -> subprocess.Popen[str]:
        script = _bridge_script()
        process = subprocess.Popen(
            ["node", str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=script.parent,
        )
        if process.stdin is None or process.stdout is None:
            process.terminate()
            raise RuntimeError("could not start the Holochain transfer signal listener")
        payload = {
            "operation": "listen-transfer-signals",
            "admin_url": self.admin_url,
            "app_url": self.app_url,
            "app_token": self.app_token,
            "signing_credentials_file": str(self.signing_credentials_path),
            "role_name": self.role_name,
        }
        process.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        process.stdin.close()
        try:
            ready = json.loads(process.stdout.readline())
        except (json.JSONDecodeError, OSError) as exc:
            process.terminate()
            raise RuntimeError("Holochain transfer signal listener failed to start") from exc
        if not isinstance(ready, dict) or ready.get("status") != "listening":
            process.terminate()
            raise RuntimeError("Holochain transfer signal listener returned an invalid status")
        return process

    def probe_peer(self, remote_agent_pubkey: str) -> bool:
        result = self.call("probe-peer", remote_agent_pubkey=remote_agent_pubkey)
        if not isinstance(result, bool):
            raise RuntimeError("Holochain returned an invalid peer presence response")
        return result
