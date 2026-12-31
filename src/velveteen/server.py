from __future__ import annotations

import json
import hashlib
import math
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import threading
import time
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import torch

from .identity import agent_id_from_public_key
from .checkpoint import load_checkpoint, read_checkpoint_metadata
from .conductor_process import conductor_config
from .config import ModelConfig, TrainingConfig
from .conversation import encode_chat_prompt
from .evolution import Evolution
from .generations import ActiveModelRegistry
from .internet_learning import ReaderRotation, title as reader_title
from .model import VelveteenLM
from .parallel_registry import ParallelRegistry
from .pilot_head import PilotHead
from .tokenizer import ByteBPETokenizer

MAX_BODY_BYTES = 32 * 1024
MAX_MESSAGE_CHARS = 2_000
MAX_HISTORY_MESSAGES = 12
MAX_HISTORY_CHARS = 8_000
MAX_GENERATED_TOKENS = 128
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
DEFAULT_NETWORK_STATUS_FILE = Path("artifacts/peer-node/network-status.json")
MAX_CONNECTED_NODES = 10_001


class RequestError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _display_text(text: str) -> str:
    return "".join(
        char if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cs"} else "�"
        for char in text
    )


@dataclass
class ModelRuntime:
    model: VelveteenLM
    tokenizer: ByteBPETokenizer
    metadata: dict[str, Any]
    generation_lock: threading.Lock
    run_dir: Path

    @classmethod
    def load(cls, run_dir: Path) -> ModelRuntime:
        tokenizer = ByteBPETokenizer.load(run_dir / "tokenizer.json")
        _, metadata = read_checkpoint_metadata(run_dir)
        if metadata.get("tokenizer_id") != tokenizer.tokenizer_id:
            raise ValueError("saved tokenizer does not match checkpoint lineage")
        config = ModelConfig.from_dict(metadata["model_config"])
        model = VelveteenLM(config).cpu()
        metadata = load_checkpoint(
            run_dir,
            model,
            expected_tokenizer_id=tokenizer.tokenizer_id,
        )
        model.eval()

        training_config = metadata.get("training_config", {})
        thread_count = training_config.get("num_threads", 1) if isinstance(training_config, dict) else 1
        if isinstance(thread_count, bool) or not isinstance(thread_count, int):
            thread_count = 1
        torch.set_num_threads(max(1, min(thread_count, 8)))
        return cls(model, tokenizer, metadata, threading.Lock(), run_dir)

    @classmethod
    def load_active(cls, registry: ActiveModelRegistry, active: dict[str, Any]) -> ModelRuntime:
        try:
            runtime = cls.load(Path(active["run"]))
            if runtime.metadata["checkpoint_id"] != active["checkpoint_id"]:
                raise ValueError("active checkpoint does not match the registry")
        except (OSError, ValueError, RuntimeError):
            recovered = registry.recover_corrupt_model(active["checkpoint_id"])
            runtime = cls.load(Path(recovered["run"]))
            if runtime.metadata["checkpoint_id"] != recovered["checkpoint_id"]:
                raise ValueError("recovered checkpoint does not match the registry")
        return runtime

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float,
        seed: int | None,
    ) -> tuple[str, int, int]:
        actual_seed = secrets.randbelow(2**32) if seed is None else seed
        prompt_ids = self.tokenizer.encode(prompt, add_bos=True)
        generator = torch.Generator(device="cpu").manual_seed(actual_seed)
        with self.generation_lock:
            result_ids = self.model.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )
        continuation = self.tokenizer.decode(result_ids[len(prompt_ids):])
        return _display_text(continuation), actual_seed, min(len(prompt_ids), self.model.config.context_length)

    def _chat_inputs(self, messages: list[dict[str, str]]) -> tuple[list[int], tuple[int, ...]]:
        """Use the same checkpoint-specific prompt and stop tokens for JSON and streaming."""
        eos = self.tokenizer.special_token_id("<|eos|>")
        if self.tokenizer.chat_format:
            return encode_chat_prompt(messages, self.tokenizer), (
                self.tokenizer.special_token_id("<|message_end|>"),
                self.tokenizer.special_token_id("<|conversation_end|>"),
                eos,
            )
        # Preserve the pilot's original plain-text transcript and BOS token.
        labels = {"user": "User", "assistant": "Velveteen"}
        lines = [f"{labels[item['role']]}: {item['content']}" for item in messages]
        lines.append("Velveteen:")
        return self.tokenizer.encode("\n".join(lines), add_bos=True), (eos,)

    def generate_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float,
        seed: int | None,
    ) -> tuple[str, int, int]:
        actual_seed = secrets.randbelow(2**32) if seed is None else seed
        prompt_ids, eos_ids = self._chat_inputs(messages)
        generator = torch.Generator(device="cpu").manual_seed(actual_seed)
        with self.generation_lock:
            result_ids = self.model.generate(
                prompt_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
                eos_id=eos_ids,
            )
        continuation = self.tokenizer.decode(result_ids[len(prompt_ids):])
        return _display_text(continuation), actual_seed, min(len(prompt_ids), self.model.config.context_length)

    def generate_chat_stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float,
        seed: int | None,
        cancellation_event: threading.Event,
    ) -> tuple[Iterator[tuple[str, int]], int, int]:
        actual_seed = secrets.randbelow(2**32) if seed is None else seed
        prompt_ids, eos_ids = self._chat_inputs(messages)
        generator = torch.Generator(device="cpu").manual_seed(actual_seed)

        def pieces() -> Iterator[tuple[str, int]]:
            generated_ids: list[int] = []
            emitted = ""
            with self.generation_lock:
                for token_id in self.model.generate_tokens(
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    generator=generator,
                    eos_id=eos_ids,
                    cancellation_event=cancellation_event,
                ):
                    generated_ids.append(token_id)
                    decoded = self.tokenizer.decode(generated_ids)
                    # Keep an incomplete UTF-8 suffix buffered until later byte tokens arrive.
                    stable = decoded.rstrip("�")
                    delta = stable[len(emitted):] if stable.startswith(emitted) else stable
                    emitted = stable
                    yield _display_text(delta), len(generated_ids)
                decoded = self.tokenizer.decode(generated_ids)
                if len(decoded) > len(emitted):
                    yield _display_text(decoded[len(emitted):]), len(generated_ids)

        return pieces(), actual_seed, min(len(prompt_ids), self.model.config.context_length)


class ContributionService:
    def __init__(
        self,
        *,
        base_run: Path,
        dataset_dir: Path | None,
        identity_path: Path,
        admin_url: str | None,
        app_url: str | None,
        token_file: Path | None,
        role_name: str,
        output_dir: Path,
        shared_dir: Path,
        agent_name: str,
        steps: int,
        num_threads: int,
        conductor_passphrase_file: Path | None = None,
        app_id: str = "velveteen_network",
        aggregation_dataset: Path | None = None,
        aggregation_agents: frozenset[str] = frozenset(),
        aggregation_output: Path = Path("artifacts/rounds"),
        model_registry: ActiveModelRegistry | None = None,
        internet_education: bool = False,
        book_discovery: bool = False,
    ) -> None:
        self.base_run = base_run.expanduser()
        self.dataset_dir = dataset_dir.expanduser() if dataset_dir is not None else None
        self.identity_path = identity_path.expanduser()
        self.admin_url = admin_url
        self.app_url = app_url
        self.token_file = token_file.expanduser() if token_file is not None else None
        self.role_name = role_name
        self.output_dir = output_dir.expanduser()
        self.shared_dir = shared_dir.expanduser()
        self.agent_name = agent_name
        self.steps = steps
        self.num_threads = num_threads
        self.conductor_passphrase_file = conductor_passphrase_file
        self.app_id = app_id
        self.aggregation_dataset = aggregation_dataset
        self.aggregation_agents = aggregation_agents
        self.aggregation_output = aggregation_output
        self.model_registry = model_registry
        if (internet_education or book_discovery) and not isinstance(model_registry, Evolution):
            raise ValueError("internet readers require independent local evolution")
        self.internet_education = internet_education or book_discovery
        self.book_discovery = book_discovery
        self.experts = model_registry.experts if isinstance(model_registry, Evolution) else None
        self._lock = threading.Lock()
        self._job: dict[str, Any] = {"status": "idle"}
        self._round_deadline: float | None = None
        self._cancel_training = threading.Event()
        self._join_job: dict[str, Any] = {"status": "idle"}
        self._peer_status: dict[str, Any] | None = None
        self._peer_status_at = 0.0
        self._checking_peer = False

    def _client(self, *, contribution_session: bool = False) -> Any:
        from .holochain_bridge import HolochainClient

        return HolochainClient(
            admin_url=self.admin_url,
            app_url=self.app_url,
            token_file=self.token_file,
            role_name=self.role_name,
            contribution_session=contribution_session,
        )

    def _connect_client(self) -> Any:
        from .holochain_bridge import issue_app_token

        if self.conductor_passphrase_file is None:
            return self._client()

        admin = urlsplit(self.admin_url)
        app = urlsplit(self.app_url)
        if any(url.scheme != "ws" or url.hostname not in ALLOWED_HOSTS or url.port is None
               for url in (admin, app)):
            raise ValueError("Managed Holochain requires local ws:// admin and app URLs with explicit ports.")

        def listening(url: Any) -> bool:
            try:
                with socket.create_connection((url.hostname, url.port), timeout=0.5):
                    return True
            except OSError:
                return False

        if not listening(admin):
            if listening(app):
                raise RuntimeError(f"App port {app.port} is occupied. Stop the previous conductor or resolve the port conflict.")
            sandbox = Path(".hc")
            if not sandbox.is_file():
                raise RuntimeError("Start the dashboard from the checkout containing your saved .hc sandbox.")
            entries = sandbox.read_text(encoding="utf-8").splitlines()
            if len(entries) != 1 or not Path(entries[0]).is_dir():
                raise RuntimeError("Automatic startup requires one existing sandbox in .hc. Start your chosen sandbox manually.")
            hc = shutil.which("hc")
            if not hc or not shutil.which("holochain"):
                raise RuntimeError("Start the dashboard from a shell with Holochain 0.7.2 on PATH.")
            passphrase = self.conductor_passphrase_file
            info = passphrase.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                raise ValueError("The conductor passphrase must be in a private regular file (mode 600).")
            self._join_job_update(message="Starting the saved Holochain conductor.")
            with passphrase.open("rb") as secret:
                process = subprocess.Popen(
                    [hc, "sandbox", "--piped", f"--force-admin-ports={admin.port}", "run", "--all"],
                    stdin=secret,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            deadline = time.monotonic() + 30
            while not listening(admin):
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("The saved conductor did not start. Check its passphrase and ports, then try again.")
                time.sleep(0.25)

        try:
            client = self._client()
            client.local_agent_pubkey()
            return client
        except (FileNotFoundError, RuntimeError) as error:
            if listening(app) and "InvalidTokenError" not in str(error) and not isinstance(error, FileNotFoundError):
                raise

        self._join_job_update(message="Renewing the local Holochain app token.")
        issue_app_token(
            admin_url=self.admin_url, app_id=self.app_id, output_path=self.token_file,
            app_port=app.port, replace=True,
        )
        return self._client()

    def peer_status(self, *, refresh: bool = False) -> dict[str, Any]:
        if isinstance(self.model_registry, Evolution) and self.token_file is None:
            return {"status": "local"}
        if not self.identity_path.exists():
            return {"status": "identity_missing"}
        with self._lock:
            if not refresh and self._peer_status is not None and time.monotonic() - self._peer_status_at < 30:
                return dict(self._peer_status)
        try:
            if isinstance(self.model_registry, ParallelRegistry):
                from .coordination import profiles_by_id
                from .identity import load_identity, public_key_bytes

                client = self._client()
                agent = agent_id_from_public_key(public_key_bytes(load_identity(self.identity_path)))
                author = client.local_agent_pubkey()
                profile = profiles_by_id(client, [agent]).get(agent)
                if profile and profile["holochain_agent_pubkey"] == author:
                    status = {"status": "connected", "agent_id": agent, "holochain_agent_pubkey": author}
                else:
                    status = {"status": "not_joined", "agent_id": agent}
            else:
                from .peer_transport import peer_registration_status

                status = peer_registration_status(identity_path=self.identity_path, holochain=self._client())
        except Exception as exc:
            status = {"status": "unavailable", "message": str(exc)[:300]}
        with self._lock:
            self._peer_status = status
            self._peer_status_at = time.monotonic()
            return dict(status)

    def _managed_peer_status(self):
        # Never strand the stop control behind a slow conductor RPC.
        def refresh():
            try:
                self.peer_status(refresh=True)
            finally:
                with self._lock:
                    self._checking_peer = False

        with self._lock:
            stale = self._peer_status is None or time.monotonic() - self._peer_status_at >= 30
            if stale and not self._checking_peer:
                self._checking_peer = True
                threading.Thread(target=refresh, daemon=True, name="velveteen-peer-check").start()
            return dict(self._peer_status or {"status": "checking"})

    @property
    def learner(self):
        if self.model_registry:
            from .learning_control import LearningControl
            control = LearningControl(self.model_registry.path)
            if control.registration.is_file():
                return control
        return None

    def _learning_request(self, control, enabled, job_id=None):
        from .identity import load_identity, public_key_bytes
        if enabled and isinstance(self.model_registry, PilotHead):
            try:
                status = self.model_registry.read()["pilot_status"]
                if status not in {"seed", "approved"}:
                    raise ValueError
            except (OSError, ValueError):
                raise RequestError(409, "pilot_blocked", "Restore the verified pilot generation before training.")
        if enabled and self.peer_status(refresh=True)["status"] != "connected":
            raise RequestError(409, "not_enrolled", "Connect this enrolled Holochain identity first.")
        try:
            # The current session ID can still stop a learner if its identity file became unavailable.
            agent = (agent_id_from_public_key(public_key_bytes(load_identity(self.identity_path)))
                     if enabled else control.current().get("agent"))
            return control.set(enabled, agent, job_id)
        except (ValueError, OSError) as exc:
            raise RequestError(409, "learner_state", str(exc)) from exc

    def status(self) -> dict[str, Any]:
        with self._lock:
            job = dict(self._job)
            if self._round_deadline is not None and job.get("phase") in {"resource_wait", "reader_wait"}:
                job["remaining_seconds"] = max(0, math.ceil(self._round_deadline - time.monotonic()))
            join_job = dict(self._join_job)
        control = self.learner
        if control:
            job = control.job()
        evolution = isinstance(self.model_registry, Evolution)
        bank = {}
        if self.experts is not None:
            try:
                bank["experts"] = self.experts.summary(self.model_registry.read()["active"])
            except (OSError, ValueError, RuntimeError):
                bank["experts"] = {"damaged": True, "message": "Check the local model history."}
        # A slow conductor must not gate a local start or hide Stop.
        background_probe = (self.token_file is not None
                            and (evolution or control or job["status"] in {"queued", "running"}))
        return {
            "configured": True,
            **bank,
            **({"evolution": True, "sharing": self.token_file is not None} if evolution else {}),
            **({"internet_education": True} if self.internet_education else {}),
            **({"book_discovery": True, "storage_gib": self.model_registry.storage_gib} if self.book_discovery else {}),
            "enabled": job["worker_online"] if control else self.dataset_dir is not None,
            "peer": self._managed_peer_status() if background_probe else self.peer_status(),
            "join": join_job,
            "job": job,
        }

    def join(self) -> dict[str, Any]:
        if self.token_file is None:
            raise RequestError(409, "local_only", "This learner is configured for local training only.")
        with self._lock:
            if self._join_job.get("status") in {"queued", "running"}:
                raise RequestError(409, "join_in_progress", "Holochain connection is already in progress.")
            self._join_job = {
                "status": "queued",
                "message": "Connecting to the local Holochain app.",
            }
        worker = threading.Thread(target=self._run_join, name="velveteen-peer-join", daemon=True)
        worker.start()
        with self._lock:
            return dict(self._join_job)

    def disconnect(self) -> dict[str, Any]:
        if self.token_file is None:
            raise RequestError(409, "local_only", "This learner is configured for local training only.")
        if self.learner and self.learner.job()["status"] == "running":
            raise RequestError(409, "holochain_busy", "Stop training before disconnecting.")
        with self._lock:
            if self._join_job.get("status") in {"queued", "running"} or self._job.get("status") in {"queued", "running"}:
                raise RequestError(409, "holochain_busy", "Wait for the current connection or training job to finish.")
            self._join_job = {"status": "running", "action": "disconnect", "message": "Disconnecting from Holochain."}
        try:
            if self.conductor_passphrase_file is None:
                raise RequestError(409, "external_conductor", "Stop Holochain from the terminal where you started it.")
            admin = urlsplit(self.admin_url)
            if admin.hostname not in ALLOWED_HOSTS or admin.port is None:
                raise ValueError("Disconnect requires a local Holochain admin URL.")
            sandbox = Path(".hc")
            entries = sandbox.read_text(encoding="utf-8").splitlines() if sandbox.is_file() else []
            if len(entries) != 1:
                raise RequestError(409, "sandbox_unavailable", "Disconnect requires one saved sandbox in .hc.")
            config = (Path(entries[0]) / "conductor-config.yaml").resolve()
            processes = subprocess.check_output(["ps", "-axww", "-o", "pid=,uid=,command="], text=True)
            for line in processes.splitlines():
                fields = line.split(maxsplit=2)
                if len(fields) != 3 or fields[1] != str(os.getuid()):
                    continue
                pid, _, cmd = fields
                if conductor_config(pid, cmd) != config:
                    continue
                try:
                    os.kill(int(pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass

            deadline = time.monotonic() + 10
            while True:
                try:
                    with socket.create_connection((admin.hostname, admin.port), timeout=0.5):
                        pass
                except OSError:
                    break
                if time.monotonic() >= deadline:
                    raise RequestError(409, "conductor_still_running", "The conductor is still running. Check its terminal and try again.")
                time.sleep(0.25)
            with self._lock:
                self._peer_status = {"status": "disconnected"}
                self._peer_status_at = time.monotonic()
                self._join_job = {"status": "idle"}
            return self.status()
        except Exception:
            self._join_job_update(status="idle")
            raise

    def _run_join(self) -> None:
        try:
            from .identity import create_identity
            from .peer_transport import register_peer_identity

            self._join_job_update(status="running", message="Creating or loading the local signing identity.")
            if isinstance(self.model_registry, Evolution):
                from .identity import load_identity, public_key_bytes
                agent = agent_id_from_public_key(public_key_bytes(load_identity(self.identity_path)))
                if agent != self.model_registry.agent:
                    raise ValueError("Restore the signing identity for this lineage.")
            client = self._connect_client()
            created = not self.identity_path.exists()
            if created:
                create_identity(self.identity_path)
            result = register_peer_identity(
                identity_path=self.identity_path,
                holochain=client,
            )
            connected = {
                "status": "connected",
                "agent_id": result["agent_id"],
                "holochain_agent_pubkey": result["holochain_agent_pubkey"],
            }
            with self._lock:
                self._peer_status = connected
                self._peer_status_at = time.monotonic()
                self._join_job = {
                    "status": "complete",
                    "message": "Local identity joined the Holochain peer network.",
                    "agent_id": result["agent_id"],
                    "identity_created": created,
                }
        except Exception as exc:
            self._join_job_update(status="failed", message=str(exc)[:400])

    def _join_job_update(self, **values: Any) -> None:
        with self._lock:
            self._join_job.update(values)

    def start(self, *, storage_gib: int | None = None) -> dict[str, Any]:
        if storage_gib is not None and (not self.book_discovery or type(storage_gib) is not int
                                        or storage_gib not in Evolution.STORAGE_CHOICES):
            raise RequestError(400, "invalid_storage_limit", "Choose a local storage limit of 2, 4 or 8 GiB.")
        if isinstance(self.model_registry, Evolution):
            try:
                state = self.model_registry.read()
                if self.experts is not None and self.experts.snapshot(state["active"]).damaged:
                    raise ValueError("restore the local expert history before training")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise RequestError(409, "evolution_blocked", "Restore the local history before training.") from exc
        if control := self.learner:
            return self._learning_request(control, True)
        if isinstance(self.model_registry, PilotHead):
            try:
                if self.model_registry.read()["pilot_status"] != "waiting_for_policy":
                    raise ValueError
            except (OSError, ValueError):
                raise RequestError(409, "pilot_blocked", "Check the pilot enrollment and verified generation.")
        if isinstance(self.model_registry, ParallelRegistry):
            raise RequestError(409, "use_learner", "Start the registered committee learner to enable training.")
        if self.dataset_dir is None:
            raise RequestError(503, "training_not_configured", "Start the dashboard with a prepared local dataset to enable training.")
        if self.model_registry and (self.model_registry.path.with_suffix(".sync-status.json").exists()
                                    or (self.model_registry.path.is_file() and self.model_registry.read().get("education_policy"))):
            raise RequestError(409, "use_learner", "Use the configured autonomous learner for this registry.")
        with self._lock:
            if self._join_job.get("action") == "disconnect" and self._join_job.get("status") == "running":
                raise RequestError(409, "holochain_busy", "Wait for Holochain to disconnect.")
            if self._job.get("status") in {"queued", "running"}:
                raise RequestError(409, "training_in_progress", "A local training contribution is already running.")
            if storage_gib is not None:
                self.model_registry.storage_gib = storage_gib
            job_id = str(time.time_ns())
            cancel = self._cancel_training = threading.Event()
            self._job = {
                "id": job_id,
                "status": "queued",
                "phase": "waiting",
                "message": ("Preparing local learning." if isinstance(self.model_registry, Evolution)
                            else "Waiting for the local Holochain connection."),
                "contribution_id": None,
                "rounds_shared": 0,
            }
            queued = dict(self._job)
        worker = threading.Thread(target=self._run, args=(job_id, cancel), name="velveteen-contribution", daemon=True)
        worker.start()
        return queued

    def stop(self, job_id: str) -> dict[str, Any]:
        if control := self.learner:
            return self._learning_request(control, False, job_id)
        with self._lock:
            if self._job.get("id") != job_id or self._job.get("status") not in {"queued", "running"}:
                raise RequestError(409, "training_not_stoppable", "This training session is no longer active.")
            self._cancel_training.set()
            self._clear_wait()
            self._job.update(phase="stopping", message="Stopping local training…")
            return dict(self._job)

    def _clear_wait(self) -> None:
        # Caller holds the job lock. Monotonic deadlines never cross the API.
        self._round_deadline = None
        self._job.pop("interval_seconds", None)
        self._job.pop("wait_reason", None)

    def _set_job(self, job_id: str, **values: Any) -> None:
        with self._lock:
            if self._job.get("id") == job_id:
                if values.get("status") in {"cancelled", "failed"}:
                    self._clear_wait()
                self._job.update(values)

    def _aggregate_after_training(self, bundle_dir: Path, bundle: dict[str, Any], base_run: Path) -> dict[str, Any]:
        from .federation import aggregate_contributions
        from .peer_transport import _bundle_manifest

        if self.aggregation_dataset is None:
            return {}
        local_agent = bundle["agent_id"]
        parent_id = bundle["parent_checkpoint_id"]
        peer_updates: dict[str, tuple[tuple[str, str], Path]] = {}
        for path in self.shared_dir.iterdir():
            if len(path.name) != 64 or not path.is_dir() or path.is_symlink():
                continue
            try:
                manifest = _bundle_manifest(path, verify_delta=False)
            except (OSError, ValueError):
                continue
            agent = manifest["agent_id"]
            if agent == local_agent or agent not in self.aggregation_agents:
                continue
            if manifest["parent_checkpoint_id"] != parent_id:
                continue
            created_at = manifest.get("created_utc")
            if not isinstance(created_at, str):
                continue
            order = (created_at, manifest["contribution_id"])
            if agent not in peer_updates or order > peer_updates[agent][0]:
                peer_updates[agent] = (order, path)
        if not peer_updates:
            return {"status": "waiting", "message": "Candidate pending: sync an update from a trusted peer on the same base."}

        # Use the latest compatible contribution from one trusted peer for this two-agent round.
        _, peer_bundle = max(peer_updates.values())
        output = self.aggregation_output / bundle["contribution_id"].removeprefix("sha256:")
        result = aggregate_contributions(
            base_run=base_run,
            contribution_dirs=[bundle_dir, peer_bundle],
            trusted_agent_ids=set(self.aggregation_agents) | {local_agent},
            evaluation_dataset_dir=self.aggregation_dataset,
            output_dir=output,
        )
        return {
            "status": "saved",
            "message": "Candidate checkpoint saved for review.",
            "checkpoint_id": result["checkpoint_id"],
            "output": str(output),
        }

    def _run(self, job_id: str, cancel: threading.Event) -> None:
        if not self.model_registry:
            return self._run_local(job_id, cancel)
        from .learning_control import LearningControl, exclusive
        control = LearningControl(self.model_registry.path)
        try:
            with exclusive(control.owner):
                if control.registration.exists() or self.model_registry.path.with_suffix(".sync-status.json").exists():
                    self._set_job(job_id, status="failed", message="Use the registered peer learner.")
                    return
                if isinstance(self.model_registry, Evolution):
                    self._run_evolution(job_id, cancel)
                else:
                    self._run_local(job_id, cancel)
        except BlockingIOError:
            self._set_job(job_id, status="failed", message="Another learner already owns this registry.")

    def _run_evolution(self, job_id, cancel):
        from .evolution_exchange import Exchange, publish
        from .pacing import AdaptivePacer

        head, client, shared, pending = self.model_registry, None, 0, None
        rotation = None
        exchange = Exchange(head, self.shared_dir)
        bank = self.experts
        shard_exchange = pending_shard = None
        sent = accepted = completed = 0
        pacer = AdaptivePacer()

        def report_reader(progress):
            self._set_job(job_id, reader=progress)
            self._advance_round(cancel, "reading", "Verifying each book before use.")

        try:
            if self.book_discovery:
                from .book_discovery import BookDiscovery
                rotation = BookDiscovery(head)
            else:
                rotation = ReaderRotation(head.root) if self.internet_education else None
            while not cancel.is_set():
                pace = pacer.decision()
                if pace.blocked or not head.space_available():
                    delay = pace.delay if pace.blocked else 30
                    reason = pace.reason if pace.blocked else "Low storage for local learning"
                    if not pace.blocked and self.book_discovery:
                        reason = (f"Storage paused. Free disk space or stop to review the "
                                  f"{head.storage_gib} GiB learning limit. Checkpoints are kept.")
                    if self._advance_round(cancel, "resource_wait", reason,
                                           deadline=time.monotonic() + delay, interval=delay):
                        cancel.wait(delay)
                    continue
                message = "Learning from the current local model."
                reader = None
                if rotation:
                    reader, wait = rotation.acquire(cancel, report_reader)
                    self._set_job(job_id, reader=rotation.current)
                    if reader is None:
                        reason = ("Waiting for a new eligible book. Retrying automatically." if self.book_discovery
                                  else "No verified reader is available. Retrying automatically.")
                        if self._advance_round(cancel, "reader_wait", reason,
                                               deadline=time.monotonic() + wait, interval=wait):
                            cancel.wait(wait)
                        continue
                    message = "Chat stays on the current model until evaluation passes."
                if not self._advance_round(cancel, "training", message):
                    break
                if rotation:
                    active = head.train(self.steps, self.num_threads, cancel, reader=reader)
                else:
                    active = head.train(self.steps, self.num_threads, cancel)
                if bank is not None and self._advance_round(cancel, "specializing", "Training and checking a local expert."):
                    shard = bank.learn(reader, self.steps, cancel)
                    if shard is not None and self.token_file is not None:
                        pending_shard = head.read()["active"], shard
                if rotation:
                    rotation.complete()
                    self._set_job(job_id, reader=rotation.current)
                message = ("Local update passed evaluation." if active else
                           "The base model stayed unchanged after evaluation.")
                if self.token_file is not None and self._advance_round(cancel, "sharing", message):
                    pending = active or pending
                    try:
                        if client is None:
                            client = self._client(contribution_session=True)
                        if bank is not None:
                            from . import expert_exchange
                            if pending_shard and pending_shard[0] != head.read()["active"]:
                                pending_shard = None
                            if pending_shard:
                                source, (weights, evidence) = pending_shard
                                try:
                                    expert_exchange.publish(head, source, weights, self.shared_dir, client, cancel,
                                                            evidence=evidence)
                                except InterruptedError:
                                    raise
                                except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                                    message += " Expert publication paused."
                                else:
                                    sent += 1
                                    self._set_job(job_id, experts_shared=sent)
                                    pending_shard = None
                            try:
                                if shard_exchange is None:
                                    shard_exchange = expert_exchange.Exchange(head, self.shared_dir)
                                offered = shard_exchange.receive(client, cancel)
                                if offered is not None and bank.include(offered, cancel):
                                    accepted += 1
                                    self._set_job(job_id, experts_accepted=accepted)
                            except InterruptedError:
                                raise
                            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                                message += " Peer expert unavailable or rejected."
                        if pending:
                            try:
                                result = publish(head, pending, self.shared_dir, client, cancel)
                            except InterruptedError:
                                raise
                            except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                                message += " Could not publish this update. Local learning continues."
                            else:
                                pending = None
                                shared += 1
                                self._set_job(job_id, rounds_shared=shared, contribution_id=result["contribution_id"])
                        if exchange.receive(client, cancel):
                            pending = None
                            message += " A peer model also improved the local result."
                    except InterruptedError:
                        raise
                    except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                        message += " Holochain exchange paused. Local learning continues."
                        if client is not None:
                            client.close()
                            client = None
                # The next iteration rechecks Stop, capacity and reader
                # availability immediately. Keep the result visible while it runs.
                completed += 1
                self._set_job(job_id, generation=head.read()["active"]["generation"],
                              rounds_completed=completed, last_round=message)
        except Exception as exc:
            if not isinstance(exc, InterruptedError) or not cancel.is_set():
                self._set_job(job_id, status="failed", phase="failed", message=str(exc)[:400])
                return
        finally:
            if self.book_discovery and rotation is not None:
                rotation.close()
            if client is not None:
                client.close()
        self._set_job(job_id, status="cancelled", phase="cancelled", message="Training stopped.")

    def _run_local(self, job_id: str, cancel: threading.Event) -> None:
        client = None
        try:
            from .federation import create_contribution
            from .pacing import AdaptivePacer
            from .peer_transport import PeerBundleStore, peer_registration_status, publish_contribution_bundle
            from .pilot_storage import PilotStorage

            client = self._client(contribution_session=True)
            registration = peer_registration_status(identity_path=self.identity_path, holochain=client)
            if registration.get("status") != "connected":
                raise RuntimeError("Connect this local Holochain identity before training a shared contribution.")

            with self._lock:
                self._peer_status, self._peer_status_at = registration, time.monotonic()
            standalone = self.model_registry is None or isinstance(self.model_registry, PilotHead)
            storage = PilotStorage(self.output_dir, self.shared_dir, registration["agent_id"],
                                   standalone=standalone and self.aggregation_dataset is None)
            pacer = AdaptivePacer()
            store = None
            round_number = 0
            while not cancel.is_set():
                base_run = self.base_run
                if self.model_registry:
                    state = self.model_registry.read()
                    if isinstance(self.model_registry, PilotHead) and state["pilot_status"] != "waiting_for_policy":
                        raise ValueError("use the enrolled pilot learner for this generation")
                    active = state["active"]
                    base_run = Path(active["run"])
                checkpoint, metadata = read_checkpoint_metadata(base_run)
                if self.model_registry and (active["run"] != str(base_run.resolve())
                                            or active["checkpoint_id"] != metadata["checkpoint_id"]):
                    raise ValueError("the active model changed before training began; retry the training session")
                capacity = storage.prepare((checkpoint / "model.safetensors").stat().st_size)
                self._set_job(job_id, storage=capacity.storage)
                pace = pacer.decision(storage_fraction=1.0 if capacity.blocked else capacity.fraction)
                if pace.blocked:
                    deadline = time.monotonic() + pace.delay
                    reason = capacity.blocked or pace.reason
                    if deadline > time.monotonic() and self._advance_round(
                        cancel, "resource_wait", reason, deadline=deadline, interval=pace.delay,
                    ):
                        cancel.wait(max(0, deadline - time.monotonic()))
                    continue
                round_number += 1
                if not self._advance_round(cancel, "training", f"Training round {round_number} on this machine."):
                    break
                bundle_dir = self.output_dir / f"{job_id}-{round_number}"
                bundle = create_contribution(
                    base_run=base_run,
                    dataset_dir=self.dataset_dir,
                    identity_path=self.identity_path,
                    output_dir=bundle_dir,
                    training_config=TrainingConfig(
                        steps=self.steps, num_threads=self.num_threads, seed=secrets.randbits(32),
                    ),
                    agent_name=self.agent_name,
                    cancel=cancel,
                )
                if not self._advance_round(cancel, "sharing", f"Publishing the signed update from round {round_number}."):
                    break
                if isinstance(self.model_registry, PilotHead) and self.model_registry.read() != state:
                    raise ValueError("the verified pilot parent changed during training")
                if store is None:
                    store = PeerBundleStore(self.shared_dir)
                existing = os.path.lexists(self.shared_dir / bundle["contribution_id"][7:])
                published = publish_contribution_bundle(
                    bundle_dir=bundle_dir,
                    base_run=base_run,
                    identity_path=self.identity_path,
                    share_dir=self.shared_dir,
                    holochain=client, cancel=cancel, store=store,
                )
                self._set_job(
                    job_id,
                    rounds_shared=round_number,
                    contribution_id=published["contribution_id"],
                    training_metrics=bundle.get("metrics"),
                )
                if not existing and not published.get("already_published"):
                    storage.confirmed(bundle_dir, published["contribution_id"])
                if self.aggregation_dataset is not None and self._advance_round(
                    cancel, "aggregating", "Checking signed updates for a candidate checkpoint.",
                ):
                    try:
                        deadline = time.monotonic() + 120
                        while not cancel.is_set():
                            aggregation = self._aggregate_after_training(bundle_dir, bundle, base_run)
                            self._set_job(job_id, aggregation=aggregation)
                            if aggregation["status"] != "waiting" or time.monotonic() >= deadline:
                                break
                            cancel.wait(5)
                    except (OSError, ValueError, RuntimeError) as exc:
                        self._set_job(job_id, aggregation={"status": "failed", "message": f"Candidate not saved: {exc}"[:400]})
        except InterruptedError as exc:
            if not cancel.is_set():
                self._set_job(job_id, status="failed", phase="failed", message=str(exc)[:400])
                return
        except Exception as exc:
            self._set_job(job_id, status="failed", phase="failed", message=str(exc)[:400])
            return
        finally:
            if client is not None:
                client.close()
        self._set_job(job_id, status="cancelled", phase="cancelled", message="Training stopped.")

    def _advance_round(self, cancel: threading.Event, phase: str, message: str, *,
                       deadline: float | None = None, interval: float = 0) -> bool:
        with self._lock:
            if cancel.is_set():
                return False
            self._clear_wait()
            if deadline is not None:
                self._round_deadline = deadline
                self._job.update(interval_seconds=interval, wait_reason=message)
            self._job.update(status="running", phase=phase, message=message)
            return True


class LocalHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 16

    def __init__(
        self,
        port: int,
        runtime: ModelRuntime | None,
        network_status_file: Path,
        contribution_service: ContributionService | None = None,
        model_registry: ActiveModelRegistry | None = None,
        language_progress_dir: Path | None = None,
        curriculum_ledger: Path | None = None,
        curriculum_participant_id: str | None = None,
    ) -> None:
        self._runtime = runtime
        self._pilot_active = None
        self._runtime_lock = threading.Lock()
        self._proof_lock = threading.Lock()
        self._checked_revision = None
        self.model_registry = model_registry
        self.language_progress_dir = language_progress_dir.expanduser() if language_progress_dir else None
        self.curriculum_ledger = curriculum_ledger.expanduser() if curriculum_ledger else None
        self.curriculum_participant_id = curriculum_participant_id
        self.network_status_file = network_status_file.expanduser()
        self.contribution_service = contribution_service
        self.generation_lock = threading.Lock()
        self.generations: dict[str, threading.Event] = {}
        super().__init__(("127.0.0.1", port), LocalRequestHandler)

    def registry_state(self):
        """Check committee proofs once per local registry revision, never per browser poll."""
        from .synchronization import IDENTITY_FIELDS
        registry = self.model_registry
        if not isinstance(registry, ParallelRegistry):
            return registry.read()
        with self._proof_lock:
            info = registry.path.stat()
            revision = (info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns)
            if revision != self._checked_revision:
                state = registry.read()
                tip = registry.selected_tip(state)
                active = state["active"]
                if (any(active[key] != tip[key] for key in (*IDENTITY_FIELDS, "model_id", "generation"))
                        or active.get("education") != tip.get("education")
                        or any(record["action"] != "committee" for record in state["history"])):
                    raise ValueError("committee proof does not match the installed generation")
                self._checked_state = state
                self._checked_revision = revision
            return self._checked_state

    def pilot_snapshot(self):
        """Return one immutable model reference and the proof status for that same reply."""
        with self._runtime_lock:
            try:
                state = self.registry_state()
                active = state["active"]
                bank = getattr(self.model_registry, "experts", None)
                selection = bank.snapshot(active) if bank is not None else None
                revision = selection.revision if selection else None
                if (self._runtime is None or self._runtime.metadata["checkpoint_id"] != active["checkpoint_id"]
                        or self._runtime.metadata.get("expert_revision") != revision):
                    candidate = ModelRuntime.load(Path(active["run"]))
                    if candidate.metadata["checkpoint_id"] != active["checkpoint_id"]:
                        raise ValueError("the selected checkpoint changed while loading")
                    if revision:
                        from .experts import attach
                        candidate.model = attach(candidate.model, selection.tensors)
                        candidate.metadata["expert_revision"] = revision
                    self._runtime = candidate
                self._pilot_active = active
                status = state["pilot_status"]
            except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
                if self._pilot_active is None:
                    raise ValueError("No verified pilot model is available.") from error
                active = self._pilot_active
                status = "blocked"
            return self._runtime, {"status": status, **{k: active[k] for k in (
                "generation", "model_id", "checkpoint_id")},
                **({"expert_revision": self._runtime.metadata["expert_revision"]}
                   if "expert_revision" in self._runtime.metadata else {})}

    @property
    def runtime(self) -> ModelRuntime:
        if isinstance(self.model_registry, (PilotHead, Evolution)):
            return self.pilot_snapshot()[0]
        if self.model_registry is None:
            if self._runtime is None:
                raise ValueError("No verified model is installed.")
            return self._runtime
        with self._runtime_lock:
            active = self.registry_state()["active"]
            if self._runtime is None or self._runtime.metadata["checkpoint_id"] != active["checkpoint_id"]:
                self._runtime = ModelRuntime.load_active(self.model_registry, active)
            return self._runtime


class LocalRequestHandler(BaseHTTPRequestHandler):
    server_version = "VelveteenLocal/0.1"
    protocol_version = "HTTP/1.1"

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; "
            "img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        super().end_headers()

    @property
    def runtime(self) -> ModelRuntime:
        return self.server.runtime  # type: ignore[attr-defined, no-any-return]

    def log_message(self, format: str, *args: object) -> None:
        print(f"{self.log_date_time_string()} {format % args}", flush=True)

    def _send_json(self, status: int, value: object) -> None:
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, code: str, message: str) -> None:
        self._send_json(status, {"error": {"code": code, "message": message}})

    def _send_sse_event(self, event: str, value: object) -> None:
        body = f"event: {event}\ndata: {json.dumps(value, ensure_ascii=False, separators=(',', ':'))}\n\n".encode("utf-8")
        self.wfile.write(body)
        self.wfile.flush()

    def _stream_chat_response(self, messages: list[dict[str, str]], body: dict[str, Any]) -> None:
        request_id = body.get("request_id")
        if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", request_id):
            raise RequestError(400, "invalid_request_id", "A short safe request_id is required for streamed chat.")
        with self.server.generation_lock:
            if request_id in self.server.generations:
                raise RequestError(409, "duplicate_request_id", "That generation request is already active.")
            if len(self.server.generations) >= 8:
                raise RequestError(429, "generation_limit", "The local dashboard already has eight active generations.")
            cancellation = threading.Event()
            self.server.generations[request_id] = cancellation
        started = time.perf_counter()
        generated_tokens = 0
        headers_sent = False
        try:
            try:
                runtime = self.runtime
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                raise RequestError(503, "active_model_unavailable", "No verified model checkpoint is ready.") from exc
            options = self._generation_options(body, runtime)
            pieces, seed, context_tokens = runtime.generate_chat_stream(
                messages, **options, cancellation_event=cancellation,
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "close")
            self.end_headers()
            headers_sent = True
            self.close_connection = True
            self._send_sse_event("start", {
                "request_id": request_id,
                "seed": seed,
                "checkpoint_id": runtime.metadata.get("checkpoint_id"),
                **_expert_revision(runtime),
                "context_tokens": context_tokens,
                "context_length": runtime.model.config.context_length,
            })
            for delta, generated_tokens in pieces:
                if delta:
                    self._send_sse_event("token", {"text": delta})
            elapsed = max(time.perf_counter() - started, 1e-9)
            self._send_sse_event("done", {
                "request_id": request_id,
                "seed": seed,
                "checkpoint_id": runtime.metadata.get("checkpoint_id"),
                **_expert_revision(runtime),
                "context_tokens": context_tokens,
                "context_length": runtime.model.config.context_length,
                "generated_tokens": generated_tokens,
                "tokens_per_second": generated_tokens / elapsed,
                "cancelled": cancellation.is_set(),
            })
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            cancellation.set()
        except RequestError as exc:
            if not headers_sent:
                raise
            try:
                self._send_sse_event("error", {"message": exc.message, "code": exc.code})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
        except Exception as exc:
            cancellation.set()
            if not headers_sent:
                raise
            try:
                self._send_sse_event("error", {"message": str(exc)[:300]})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
        finally:
            with self.server.generation_lock:
                self.server.generations.pop(request_id, None)

    def _host_is_local(self) -> bool:
        header = self.headers.get("Host", "")
        try:
            parsed = urlsplit(f"//{header}")
            return (
                parsed.hostname in ALLOWED_HOSTS
                and parsed.port in (None, self.server.server_port)
            )
        except ValueError:
            return False

    def _origin_is_local(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        try:
            parsed = urlsplit(origin)
            return (
                parsed.scheme == "http"
                and parsed.hostname in ALLOWED_HOSTS
                and parsed.port == self.server.server_port
            )
        except ValueError:
            return False

    def _network_status(self) -> dict[str, Any]:
        path = self.server.network_status_file  # type: ignore[attr-defined]
        offline = {
            "status": "offline",
            "connected_nodes": 0,
            "checkpoint_id": None,
            "updated_at_unix_seconds": None,
        }
        # A committee actor may have a live local service without a remote
        # presence sample. Count only the locked owner with a checked profile.
        if isinstance(self.server.model_registry, ParallelRegistry):
            from .learning_control import locked
            service = self.server.contribution_service
            control = service.learner if service else None
            if control and locked(control.owner) and service._managed_peer_status().get("status") == "connected":
                offline.update(status="local", connected_nodes=1, known_profiles=1)
        try:
            info = path.lstat()
            if not path.is_file() or path.is_symlink() or info.st_size > 4_096:
                return offline
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("schema_version") != 1:
                return offline
            count = data.get("connected_nodes")
            updated = data.get("updated_at_unix_seconds")
            valid_until = data.get("valid_until_unix_seconds")
            checkpoint_id = data.get("checkpoint_id")
            if (isinstance(count, bool) or not isinstance(count, int)
                    or not 1 <= count <= MAX_CONNECTED_NODES
                    or isinstance(updated, bool) or not isinstance(updated, int)
                    or isinstance(valid_until, bool) or not isinstance(valid_until, int)
                    or checkpoint_id is not None and (not isinstance(checkpoint_id, str)
                        or not checkpoint_id.startswith("sha256:") or len(checkpoint_id) != 71)):
                return offline
            if self.server.model_registry and checkpoint_id is not None:
                try:
                    registry = self.server.model_registry
                    active = registry.seed if isinstance(registry, Evolution) else registry.read()["active"]
                except (OSError, ValueError, KeyError):
                    active = None
                if active and checkpoint_id != active["checkpoint_id"]:
                    if offline["status"] == "local":
                        return offline
                    return {**offline, "status": "incompatible", "checkpoint_id": checkpoint_id,
                            "updated_at_unix_seconds": updated}
            if valid_until <= int(time.time()):
                if offline["status"] == "local":
                    return offline
                return {
                    **offline,
                    "status": "stale",
                    "updated_at_unix_seconds": updated,
                    "checkpoint_id": checkpoint_id,
                }
            # Only the connected evolution workspace has published generation
            # reports. A private launch can still find the last status file.
            reported = data.get("network_generation")
            registry = self.server.model_registry
            service = self.server.contribution_service if isinstance(registry, Evolution) else None
            sharing = (service is not None
                       and service.token_file is not None and checkpoint_id == registry.seed["checkpoint_id"]
                       and type(reported) is int and 0 <= reported < 2**53
                       and updated <= int(time.time()))
            return {
                "status": "online",
                **({"network_generation": reported} if sharing else {}),
                "connected_nodes": count,
                "known_profiles": data.get("known_profiles"),
                "sampled_peers": data.get("sampled_peers"),
                "connected_validators": data.get("connected_validators"),
                "connected_contributors": data.get("connected_contributors"),
                "checkpoint_id": checkpoint_id,
                "updated_at_unix_seconds": updated,
            }
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return offline

    def _committee_job(self, job):
        """Keep stop available if model proof is missing or fails a replay."""
        registry = self.server.model_registry
        if not isinstance(registry, ParallelRegistry):
            return job
        stats = job.setdefault("stats", {})
        stats["protocol"] = 5
        # The root proves a count. It cannot identify this worker as an accepted leaf.
        stats.pop("accepted", None)
        stats.pop("incorporated", None)
        try:
            state = self.server.registry_state()
            if stats.get("model") != state["active"]["model_id"]:
                raise ValueError("the learner has not observed this generation yet")
        except (OSError, ValueError, KeyError, TypeError):
            job["stats"] = {"protocol": 5, "proof_status": "unavailable"}
            return job
        stats.update(proof_status="verified" if state["active"]["generation"] else "seed",
                     quorum=registry.charter["quorum"], panel_size=registry.charter["size"])
        if state.get("rolled_back") and job.get("enabled"):
            job.update(phase="awaiting_synchronization", message="Waiting for the certified model after a local rollback.")
        if not job.get("enabled") or not stats.get("group") or job.get("phase") not in {
                "acquiring", "preparing", "training", "checking", "publishing", "published", "thermal"}:
            for field in ("work_id", "group", "attempt", "deadline", "step", "steps", "stream", "windows",
                          "assignment", "dataset", "assigned_source", "verified_reader", "coverage", "authorization"):
                stats.pop(field, None)
        return job

    @staticmethod
    def _committee_history(state):
        # The chart has its own 100-point window. Keep this detail view bounded,
        # without sending signatures, membership grants, registry paths or tensors.
        rows = []
        height = state["active"].get("generation", 0)
        for record in state["history"][max(0, height-20):height]:
            manifest = record["manifest"]
            root = manifest["root"]
            rows.append({"action": "committee", "generation": manifest["generation"],
                         "model_id": manifest["model_id"], "parent_model_id": manifest["parent_model_id"],
                         "weight_hash": manifest["weight_hash"], "losses": [manifest["losses"]],
                         "included_groups": root["summary"]["groups"], "level": root.get("level"),
                         "incorporated": manifest["education"]["count"],
                         "root_votes": len((record["root_certificate"]["proof"] if "allocation" in root
                                            else record["root_certificate"])["signatures"]),
                         "final_votes": len(record["certificate"]["signatures"])})
        return rows

    def _language_progress_data(self) -> dict[str, Any]:
        root = self.server.language_progress_dir
        curriculum = None
        if self.server.curriculum_ledger is not None and self.server.curriculum_participant_id is not None:
            try:
                from .curriculum import curriculum_status

                curriculum = curriculum_status(
                    self.server.curriculum_ledger, self.server.curriculum_participant_id,
                )
            except (OSError, ValueError, json.JSONDecodeError):
                curriculum = {"status": "unavailable"}
        active_generation = None
        education = None
        registry = self.server.model_registry
        if registry is not None:
            try:
                state = self.server.registry_state() if isinstance(registry, ParallelRegistry) else registry.read()
                active = state["active"]
                if root is None and (state.get("education_policy") or state.get("version") == 5):
                    from .education import dashboard_progress
                    education = dashboard_progress(state, with_series=True)
                active_generation = {"generation": active.get("generation"), "model_id": active.get("model_id"),
                                    "checkpoint_id": active.get("checkpoint_id")}
            except (OSError, ValueError, KeyError, TypeError):
                active_generation = None
        if root is None:
            return {"configured": False, "snapshots": [], "network": self._network_status(),
                    "active_generation": active_generation, "curriculum": curriculum, "education": education}
        try:
            root.lstat()
            if not root.is_dir() or root.is_symlink():
                return {"configured": True, "snapshots": [], "network": self._network_status(),
                        "active_generation": active_generation, "curriculum": curriculum}
        except OSError:
            return {"configured": True, "snapshots": [], "network": self._network_status(),
                    "active_generation": active_generation, "curriculum": curriculum}
        snapshots: list[dict[str, Any]] = []
        for path in sorted(root.glob("*.json"), key=lambda item: item.name)[:50]:
            try:
                if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
                    continue
                raw = path.read_bytes()
                report = json.loads(raw)
                if report.get("schema_version") != 1 or not isinstance(report.get("stages"), dict):
                    continue
                lineage = report.get("lineage", {})
                training = report.get("training", {})
                data = report.get("data", {})
                stages = report["stages"]
                stage_order = ("random_initialization", "after_general_language_pretraining", "after_supervised_conversation_training")
                for stage_name in stage_order:
                    stage = stages.get(stage_name)
                    if not isinstance(stage, dict):
                        continue
                    if stage_name == "random_initialization":
                        tokens_processed = 0
                        training_hours = 0.0
                        training_loss = None
                        training_validation_loss = None
                        training_objective = None
                        documents_seen = 0
                        documents_available = 0
                        document_coverage_complete = None
                    elif stage_name == "after_general_language_pretraining":
                        run = training.get("general_language", {})
                        tokens_processed = run.get("tokens_processed")
                        training_hours = float(run["elapsed_seconds"]) / 3600 if isinstance(run.get("elapsed_seconds"), (int, float)) else None
                        run_metrics = run.get("metrics", {})
                        training_loss = run_metrics.get("train_loss")
                        training_validation_loss = run_metrics.get("validation_loss")
                        training_objective = run_metrics.get("training_objective")
                        documents_seen = run_metrics.get("training_documents_seen", run.get("unique_documents_processed"))
                        documents_available = data.get("pretraining_train_documents")
                        document_coverage_complete = run_metrics.get("training_document_coverage_complete")
                        if not isinstance(document_coverage_complete, bool) and isinstance(documents_seen, int) and isinstance(documents_available, int):
                            document_coverage_complete = documents_seen == documents_available
                    else:
                        training_runs = [training.get("general_language", {}), training.get("supervised_conversation", {})]
                        token_values = [run.get("tokens_processed") for run in training_runs]
                        tokens_processed = sum(token_values) if all(isinstance(value, int) for value in token_values) else None
                        elapsed_values = [run.get("elapsed_seconds") for run in training_runs]
                        training_hours = sum(elapsed_values) / 3600 if all(isinstance(value, (int, float)) for value in elapsed_values) else None
                        general_metrics = training_runs[0].get("metrics", {})
                        run_metrics = training_runs[1].get("metrics", {})
                        training_loss = run_metrics.get("train_loss")
                        training_validation_loss = run_metrics.get("validation_loss")
                        training_objective = run_metrics.get("training_objective")
                        seen_values = [general_metrics.get("training_documents_seen"), run_metrics.get("training_documents_seen")]
                        documents_seen = sum(seen_values) if all(isinstance(value, int) for value in seen_values) else None
                        document_values = [data.get("pretraining_train_documents"), data.get("supervised_train_documents")]
                        documents_available = sum(document_values) if all(isinstance(value, int) for value in document_values) else None
                        coverage_values = []
                        for run, metrics, available in zip(training_runs, (general_metrics, run_metrics), document_values, strict=True):
                            complete = metrics.get("training_document_coverage_complete")
                            seen = metrics.get("training_documents_seen", run.get("unique_documents_processed"))
                            coverage_values.append(complete if isinstance(complete, bool) else seen == available if isinstance(seen, int) and isinstance(available, int) else None)
                        document_coverage_complete = all(coverage_values) if all(isinstance(value, bool) for value in coverage_values) else None
                    heldout = stage.get("heldout_language", {})
                    independent = next((value for key, value in heldout.items() if "independent" in key), None)
                    conversation = stage.get("conversation_cases", {})
                    snapshots.append({
                        "snapshot_id": report.get("snapshot_id") or "sha256:" + hashlib.sha256(raw).hexdigest(),
                        "created_utc": report.get("created_utc"),
                        "experiment": report.get("experiment", "Local language experiment"),
                        "stage": stage_name,
                        "stage_label": {
                            "random_initialization": "Random initialization",
                            "after_general_language_pretraining": "After language pretraining",
                            "after_supervised_conversation_training": "After conversation training",
                        }.get(stage_name, stage_name),
                        "generation": report.get("network_generation"),
                        "checkpoint_id": lineage.get("supervised_checkpoint_id") if stage_name == "after_supervised_conversation_training" else lineage.get("pretraining_checkpoint_id") if stage_name == "after_general_language_pretraining" else None,
                        "parameters": lineage.get("trainable_parameters"),
                        "vocabulary_size": lineage.get("tokenizer_vocab_size"),
                        "tokenizer_id": lineage.get("tokenizer_id"),
                        "tokens_processed": tokens_processed,
                        "training_documents_seen": documents_seen,
                        "training_documents_available": documents_available,
                        "training_document_coverage_complete": document_coverage_complete,
                        "training_hours": training_hours,
                        "training_tokens_per_second": (training.get("supervised_conversation", {}) if stage_name == "after_supervised_conversation_training" else training.get("general_language", {})).get("metrics", {}).get("tokens_per_second"),
                        "training_loss": training_loss,
                        "training_validation_loss": training_validation_loss,
                        "training_objective": training_objective,
                        "validation_perplexity": independent.get("perplexity") if isinstance(independent, dict) else None,
                        "validation_loss": independent.get("mean_negative_log_likelihood") if isinstance(independent, dict) else None,
                        "validation_bits_per_byte": independent.get("bits_per_byte") if isinstance(independent, dict) else None,
                        "validation_source": independent.get("source") if isinstance(independent, dict) else None,
                        "category_metrics": conversation.get("category_metrics", {}),
                        "outputs": conversation.get("outputs", []),
                    })
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError, TypeError, ValueError):
                continue
        return {"configured": True, "snapshots": snapshots, "network": self._network_status(),
                "active_generation": active_generation, "curriculum": curriculum}

    def do_GET(self) -> None:
        if not self._host_is_local():
            self._send_error_json(403, "local_only", "This service accepts local browser connections only.")
            return

        path = urlsplit(self.path).path
        if path == "/api":
            self._send_json(200, {
                "name": "Velveteen local API",
                "base_url": f"http://127.0.0.1:{self.server.server_port}",
                "local_only": True,
                "endpoints": [
                    {"method": "GET", "path": "/api", "description": "API overview"},
                    {"method": "GET", "path": "/api/health", "description": "Model, checkpoint, and Holochain peer status"},
                    {"method": "POST", "path": "/api/chat", "description": "Generate a reply from a message and recent transcript"},
                    {"method": "POST", "path": "/api/chat/stop", "description": "Stop one active streamed chat generation"},
                    {"method": "POST", "path": "/api/generate", "description": "Generate text from a raw prompt"},
                    {"method": "GET", "path": "/api/peer", "description": "Local Holochain peer-profile status"},
                    {"method": "POST", "path": "/api/peer/join", "description": "Create or connect a local identity to Holochain"},
                    {"method": "GET", "path": "/api/training", "description": "Local contribution training status"},
                    {"method": "POST", "path": "/api/training", "description": "Start a local training session and share signed updates after explicit consent"},
                    {"method": "POST", "path": "/api/training/stop", "description": "Stop the specified local training session"},
                ],
                "limits": {
                    "request_bytes": MAX_BODY_BYTES,
                    "message_characters": MAX_MESSAGE_CHARS,
                    "history_messages": MAX_HISTORY_MESSAGES,
                    "generated_tokens": MAX_GENERATED_TOKENS,
                },
                "training_available": (
                    self.server.contribution_service is not None
                    and (self.server.contribution_service.dataset_dir is not None or self.server.contribution_service.learner is not None)
                ),
            })
            return
        if path == "/api/health":
            pilot = None
            try:
                if isinstance(self.server.model_registry, (PilotHead, Evolution)):
                    runtime, pilot = self.server.pilot_snapshot()
                else:
                    runtime = self.runtime
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                self._send_error_json(503, "active_model_unavailable", str(exc)[:300])
                return
            active = pilot or (self.server.registry_state()["active"] if self.server.model_registry else None)
            self._send_json(200, {
                "status": "ready",
                **({"pilot": pilot} if pilot else {}),
                "checkpoint_id": runtime.metadata.get("checkpoint_id"),
                **_expert_revision(runtime),
                "generation": active["generation"] if active and active["checkpoint_id"] == runtime.metadata["checkpoint_id"] else None,
                "network_model_id": active["model_id"] if active and active["checkpoint_id"] == runtime.metadata["checkpoint_id"] else None,
                "step": runtime.metadata.get("step"),
                "dataset_id": runtime.metadata.get("dataset_id"),
                "network": self._network_status(),
                "training_available": (
                    self.server.contribution_service is not None
                    and (self.server.contribution_service.dataset_dir is not None or self.server.contribution_service.learner is not None)
                ),
                "model": {
                    "architecture": runtime.model.config.architecture_version,
                    "context_length": runtime.model.config.context_length,
                    "vocab_size": runtime.model.config.vocab_size,
                    "parameters": runtime.model.parameter_count(),
                },
            })
            return
        if path == "/api/language-progress":
            self._send_json(200, self._language_progress_data())
            return
        if path == "/api/learning":
            registry = self.server.model_registry
            if registry is None:
                self._send_json(200, {"configured": False})
                return
            committee = isinstance(registry, ParallelRegistry)
            proof = None
            try:
                state = self.server.registry_state()
                if isinstance(registry, Evolution):
                    active = state["active"]
                    events = [row["body"] for row in state["history"][-20:]]
                    self._send_json(200, {
                        "configured": True, "managed": True, "evolution": True,
                        **({"experts": registry.experts.summary(active)} if registry.experts is not None else {}),
                        "generation": active["generation"], "model_id": active["model_id"],
                        "checkpoint_id": active["checkpoint_id"], "parent_model_id": active["parent_model_id"],
                        "history": [dict(action=e["action"], generation=e["model"]["generation"],
                                         **({"reader": e["book"]["title"] if "book" in e else reader_title(e["reader"])}
                                            if e.get("reader") else {}),
                                         model_id=e["model"]["model_id"], parent_model_id=e["model"]["parent_model_id"],
                                         weight_hash=e["model"]["weight_hash"], before=e.get("before"), after=e.get("after"))
                                    for e in events],
                    })
                    return
                if isinstance(registry, PilotHead) and state["pilot_status"] == "waiting_for_policy":
                    self._send_json(200, {"configured": False, "pilot_status": "waiting_for_policy"})
                    return
                if committee:
                    proof = "verified" if state["active"]["generation"] else "seed"
            except (OSError, ValueError, KeyError, TypeError):
                state = {"active": {}, "history": []}
                proof = "invalid" if registry.path.exists() else "awaiting"
            worker = None
            synchronization = None
            try:
                worker = json.loads(registry.path.with_suffix(".learning-status.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            try:
                synchronization = json.loads(registry.path.with_suffix(".sync-status.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            extra = {}
            if committee:
                extra = {"protocol": 5, "proof_status": proof, "approved_rounds": state["active"].get("generation"),
                         "rolled_back": bool(state.get("rolled_back")), "verified_height": len(state["history"]),
                         "quorum": registry.charter["quorum"], "panel_size": registry.charter["size"]}
                if worker:
                    worker = {key: worker[key] for key in ("status", "participant_role", "contribution_id")
                              if key in worker}
            service = self.server.contribution_service
            control = service.learner if service else None
            self._send_json(200, {
                **extra,
                "configured": True,
                "managed": committee or registry.path.with_suffix(".learner.json").is_file(),
                "education": (committee or bool(state.get("education_policy"))) and self.server.language_progress_dir is None,
                "paused": control.is_set() if control else (committee or registry.path.with_suffix(".paused").exists()),
                "worker": worker,
                "synchronization": synchronization,
                "network": self._network_status(),
                "generation": state["active"].get("generation"),
                "model_id": state["active"].get("model_id"),
                "checkpoint_id": state["active"].get("checkpoint_id"),
                "parent_model_id": state["active"].get("parent_model_id"),
                "history": self._committee_history(state) if committee else [
                    {"action": event["action"], "generation": event["model"]["generation"],
                     "model_id": event["model"]["model_id"], "parent_model_id": event["model"].get("parent_model_id"),
                     "weight_hash": event["model"].get("weight_hash"),
                     "contributors": event.get("manifest", {}).get("contributors", []),
                     "evaluations": [{"validator": agent_id_from_public_key(bytes.fromhex(vote["public_key"])),
                                      "individual": vote.get("individual", {}), "aggregate": vote["losses"]}
                                     for vote in event.get("approvals", [])],
                     "losses": [vote["losses"] for vote in event.get("approvals", [])]}
                    for event in state["history"]
                ],
            })
            return
        if path == "/api/peer":
            service = self.server.contribution_service
            if service is None:
                self._send_json(200, {"status": "not_configured"})
            else:
                self._send_json(200, service.peer_status())
            return
        if path == "/api/training":
            service = self.server.contribution_service
            if service is None:
                self._send_json(200, {"enabled": False, "job": {"status": "disabled"}})
            else:
                status = service.status()
                if isinstance(self.server.model_registry, ParallelRegistry):
                    status["job"] = self._committee_job(status["job"])
                    status["network"] = self._network_status()
                self._send_json(200, status)
            return
        if path == "/":
            self._serve_asset("index.html", "text/html; charset=utf-8")
            return
        if path == "/assets/dashboard.css":
            self._serve_asset("dashboard.css", "text/css; charset=utf-8")
            return
        if path == "/assets/dashboard.js":
            self._serve_asset("dashboard.js", "text/javascript; charset=utf-8")
            return
        if path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send_error_json(404, "not_found", "No local API route matches this path.")

    def _serve_asset(self, filename: str, content_type: str) -> None:
        asset = files("velveteen").joinpath("static", filename).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(asset)))
        self.end_headers()
        self.wfile.write(asset)

    def _read_json(self) -> dict[str, Any]:
        content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if content_type != "application/json":
            raise RequestError(415, "unsupported_media_type", "Send the request body as application/json.")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError as exc:
            raise RequestError(400, "invalid_content_length", "A valid Content-Length header is required.") from exc
        if length < 1:
            raise RequestError(400, "empty_body", "A JSON request body is required.")
        if length > MAX_BODY_BYTES:
            raise RequestError(413, "request_too_large", f"Request bodies are limited to {MAX_BODY_BYTES} bytes.")
        try:
            value = json.loads(self.rfile.read(length))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise RequestError(400, "invalid_json", "The request body must contain valid JSON.") from exc
        if not isinstance(value, dict):
            raise RequestError(400, "invalid_body", "The JSON request body must be an object.")
        return value

    @staticmethod
    def _integer(value: object, field: str, default: int, minimum: int, maximum: int) -> int:
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise RequestError(400, "invalid_option", f"{field} must be an integer from {minimum} to {maximum}.")
        return value

    @staticmethod
    def _number(value: object, field: str, default: float, minimum: float, maximum: float) -> float:
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RequestError(400, "invalid_option", f"{field} must be a number from {minimum} to {maximum}.")
        number = float(value)
        if not math.isfinite(number) or not minimum <= number <= maximum:
            raise RequestError(400, "invalid_option", f"{field} must be a number from {minimum} to {maximum}.")
        return number

    def _generation_options(self, body: dict[str, Any], runtime: ModelRuntime) -> dict[str, Any]:
        top_k_value = body.get("top_k", 40)
        if top_k_value is None:
            top_k = None
        else:
            top_k = self._integer(
                top_k_value,
                "top_k",
                40,
                1,
                runtime.model.config.vocab_size,
            )
        seed_value = body.get("seed")
        seed = None if seed_value is None else self._integer(seed_value, "seed", 0, 0, 2**32 - 1)
        return {
            "max_new_tokens": self._integer(body.get("max_new_tokens"), "max_new_tokens", 64, 1, MAX_GENERATED_TOKENS),
            "temperature": self._number(body.get("temperature"), "temperature", 0.8, 0.05, 2.0),
            "top_k": top_k,
            "top_p": self._number(body.get("top_p"), "top_p", 0.95, 0.01, 1.0),
            "seed": seed,
        }

    def _generate_response(
        self,
        prompt: str | list[dict[str, str]],
        body: dict[str, Any],
    ) -> dict[str, Any]:
        try:
            runtime = self.runtime
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            raise RequestError(503, "active_model_unavailable", "No verified model checkpoint is ready.") from exc
        options = self._generation_options(body, runtime)
        if isinstance(prompt, str):
            text, seed, context_tokens = runtime.generate(prompt, **options)
        else:
            text, seed, context_tokens = runtime.generate_chat(prompt, **options)
        return {
            "text": text,
            "seed": seed,
            "checkpoint_id": runtime.metadata.get("checkpoint_id"),
            **_expert_revision(runtime),
            "context_tokens": context_tokens,
            "context_length": runtime.model.config.context_length,
        }

    def do_POST(self) -> None:
        if not self._host_is_local() or not self._origin_is_local():
            self._send_error_json(403, "local_only", "This service accepts local browser connections only.")
            return
        path = urlsplit(self.path).path
        if path not in {"/api/chat", "/api/chat/stop", "/api/generate", "/api/training", "/api/training/stop", "/api/peer/join", "/api/peer/disconnect", "/api/learning", "/api/synchronization"}:
            self._send_error_json(404, "not_found", "No local API route matches this path.")
            return
        try:
            body = self._read_json()
            if path == "/api/chat/stop":
                request_id = body.get("request_id")
                if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", request_id):
                    raise RequestError(400, "invalid_request_id", "Specify the active streamed-chat request_id.")
                with self.server.generation_lock:
                    cancellation = self.server.generations.get(request_id)
                    if cancellation is None:
                        raise RequestError(404, "generation_not_active", "That generation is no longer active.")
                    cancellation.set()
                self._send_json(202, {"status": "stopping", "request_id": request_id})
                return
            if path == "/api/synchronization":
                registry = self.server.model_registry
                if registry is None or not registry.path.with_suffix(".sync-status.json").is_file():
                    raise RequestError(409, "sync_unconfigured", "Start the peer service with a pinned synchronization policy.")
                registry.path.with_suffix(".sync-request").touch()
                self._send_json(202, {"status": "synchronization_requested"})
                return
            if path == "/api/learning":
                registry = self.server.model_registry
                if registry is None:
                    raise RequestError(409, "learning_unconfigured", "Configure an active model registry first.")
                if isinstance(registry, (ParallelRegistry, PilotHead, Evolution)) or registry.path.with_suffix(".learner.json").is_file():
                    raise RequestError(409, "use_learner", "Use the training button and sharing consent.")
                paused = body.get("paused")
                if not isinstance(paused, bool):
                    raise RequestError(400, "invalid_setting", "Specify whether to pause learning.")
                marker = registry.path.with_suffix(".paused")
                if paused:
                    marker.touch()
                else:
                    marker.unlink(missing_ok=True)
                self._send_json(200, {"paused": paused})
                return
            if path == "/api/peer/disconnect":
                service = self.server.contribution_service
                if service is None:
                    raise RequestError(503, "holochain_not_configured", "Start the dashboard with local Holochain settings first.")
                self._send_json(200, service.disconnect())
                return
            if path == "/api/peer/join":
                service = self.server.contribution_service
                if service is None:
                    raise RequestError(503, "holochain_not_configured", "Start the dashboard with local Holochain connection settings first.")
                if body.get("confirm_join") is not True:
                    raise RequestError(400, "join_not_confirmed", "Confirm that Velveteen may create or use a local signing key and publish its public Holochain profile.")
                self._send_json(202, service.join())
                return
            if path in {"/api/training", "/api/training/stop"}:
                service = self.server.contribution_service
                if service is None:
                    raise RequestError(503, "training_not_configured", "Start the local dashboard with contribution and Holochain settings first.")
                if path == "/api/training/stop":
                    job_id = body.get("job_id")
                    if not isinstance(job_id, str) or not job_id:
                        raise RequestError(400, "invalid_job_id", "Specify the training job to stop.")
                    self._send_json(202, self._committee_job(service.stop(job_id)))
                    return
                if isinstance(service.model_registry, Evolution) and service.token_file is None:
                    if body.get("confirm_train") is not True:
                        raise RequestError(400, "training_not_confirmed", "Confirm local training first.")
                elif body.get("confirm_share") is not True:
                    raise RequestError(400, "sharing_not_confirmed", "Confirm that you want to share a signed model update and its public training metadata.")
                if service.internet_education and body.get("confirm_internet") is not True:
                    raise RequestError(400, "internet_not_confirmed", "Confirm approved internet reader downloads before training.")
                if service.book_discovery and body.get("confirm_discovery") is not True:
                    raise RequestError(400, "discovery_not_confirmed", "Confirm automatic discovery of new books before training.")
                if service.experts is not None and body.get("confirm_experts") is not True:
                    raise RequestError(400, "experts_not_confirmed", "Confirm expert training and the current sharing choice.")
                queued = service.start(storage_gib=body["storage_gib"]) if "storage_gib" in body else service.start()
                self._send_json(202, self._committee_job(queued))
                return
            if path == "/api/generate":
                prompt = body.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise RequestError(400, "invalid_prompt", "prompt must be a non-empty string.")
                if len(prompt) > MAX_HISTORY_CHARS:
                    raise RequestError(400, "prompt_too_long", f"prompt is limited to {MAX_HISTORY_CHARS} characters.")
                self._send_json(200, self._generate_response(prompt, body))
                return

            message = body.get("message")
            if not isinstance(message, str) or not message.strip():
                raise RequestError(400, "invalid_message", "message must be a non-empty string.")
            if len(message) > MAX_MESSAGE_CHARS:
                raise RequestError(400, "message_too_long", f"message is limited to {MAX_MESSAGE_CHARS} characters.")
            history = body.get("history", [])
            if not isinstance(history, list) or len(history) > MAX_HISTORY_MESSAGES:
                raise RequestError(400, "invalid_history", f"history must contain at most {MAX_HISTORY_MESSAGES} messages.")
            chat_messages: list[dict[str, str]] = []
            total_chars = len(message)
            for item in history:
                if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
                    raise RequestError(400, "invalid_history", "Each history item needs role user or assistant and string content.")
                content = item.get("content")
                if not isinstance(content, str) or len(content) > MAX_MESSAGE_CHARS:
                    raise RequestError(400, "invalid_history", f"Each history message must be a string of at most {MAX_MESSAGE_CHARS} characters.")
                total_chars += len(content)
                chat_messages.append({"role": item["role"], "content": content})
            if total_chars > MAX_HISTORY_CHARS:
                raise RequestError(400, "history_too_long", f"Combined chat text is limited to {MAX_HISTORY_CHARS} characters.")
            chat_messages.append({"role": "user", "content": message})
            if "text/event-stream" in self.headers.get("Accept", ""):
                self._stream_chat_response(chat_messages, body)
                return
            result = self._generate_response(chat_messages, body)
            self._send_json(200, {
                "reply": result["text"],
                "seed": result["seed"],
                "checkpoint_id": result["checkpoint_id"],
                **({"expert_revision": result["expert_revision"]} if "expert_revision" in result else {}),
                "context_tokens": result["context_tokens"],
                "context_length": result["context_length"],
            })
        except RequestError as exc:
            self._send_error_json(exc.status, exc.code, exc.message)
        except (KeyError, TypeError, ValueError) as exc:
            self._send_error_json(400, "invalid_request", str(exc))
        except Exception as exc:
            self.log_error("generation request failed: %s", exc)
            self._send_error_json(500, "generation_failed", "Generation failed. Check the local server terminal for details.")


def _expert_revision(runtime):
    revision = runtime.metadata.get("expert_revision")
    return {"expert_revision": revision} if revision else {}


def serve(
    run_dir: Path,
    port: int = 8000,
    network_status_file: Path = DEFAULT_NETWORK_STATUS_FILE,
    *,
    dataset_dir: Path | None = None,
    identity_path: Path | None = None,
    admin_url: str | None = None,
    app_url: str | None = None,
    app_token_file: Path | None = None,
    role_name: str = "velveteen",
    contribution_output_dir: Path = Path("artifacts/dashboard-contributions"),
    shared_dir: Path = Path("artifacts/peer-shared"),
    agent_name: str = "Velveteen participant",
    training_steps: int = 10,
    training_threads: int = 2,
    conductor_passphrase_file: Path | None = None,
    app_id: str = "velveteen_network",
    aggregation_dataset: Path | None = None,
    aggregation_agents: frozenset[str] = frozenset(),
    aggregation_output: Path = Path("artifacts/rounds"),
    active_registry: Path | None = None,
    evolution_dir: Path | None = None,
    evolution_storage_gib: int | None = None,
    internet_education: bool = False,
    book_discovery: bool = False,
    experts: bool = False,
    evaluation: list[Path] | None = None,
    rollback_evolution: bool = False,
    language_progress_dir: Path | None = None,
    curriculum_ledger: Path | None = None,
    curriculum_participant_id: str | None = None,
) -> None:
    if not 1 <= port <= 65_535:
        raise ValueError("port must be between 1 and 65535")
    if (curriculum_ledger is None) != (curriculum_participant_id is None):
        raise ValueError("curriculum progress requires both a local ledger path and participant ID")
    if (aggregation_dataset is None) != (not aggregation_agents):
        raise ValueError("automatic aggregation requires an evaluation dataset and at least one trusted peer")
    if aggregation_agents:
        from .peer_transport import _is_sha256_id

        if dataset_dir is None or any(value is None for value in (identity_path, admin_url, app_url, app_token_file)):
            raise ValueError("automatic aggregation requires a configured dashboard training service")
        if not all(_is_sha256_id(agent) for agent in aggregation_agents):
            raise ValueError("automatic aggregation requires full SHA-256 agent IDs")
    registry = ActiveModelRegistry(active_registry) if active_registry else None
    connection_values = (identity_path, admin_url, app_url, app_token_file)
    if evolution_dir is not None:
        if (registry or aggregation_dataset or not evaluation or not dataset_dir or not identity_path
                or not 1 <= training_steps <= 100 or not 1 <= training_threads <= 4):
            raise ValueError("evolution requires its own identity, dataset, holdouts, 1–100 steps and 1–4 threads")
        if any(v is not None for v in connection_values[1:]) and not all(connection_values):
            raise ValueError("configure all Holochain credentials or use local-only evolution")
        from .pilot import configured_head
        prior = configured_head(network_status_file, run_dir)
        if prior and prior.read()["pilot_status"] != "waiting_for_policy":
            raise ValueError("use a separate network status path for an independent lineage")
        registry = Evolution(evolution_dir, run_dir, identity_path, dataset_dir, evaluation,
                             storage_gib=2 if evolution_storage_gib is None else evolution_storage_gib, experts=experts)
    elif evaluation or rollback_evolution or internet_education or book_discovery or evolution_storage_gib is not None or experts:
        raise ValueError("local evaluation, internet readers and rollback require --evolution-dir")
    if registry is None:
        from .pilot import configured_head
        registry = configured_head(network_status_file, run_dir)
        if registry is not None and aggregation_dataset is not None:
            raise ValueError("approved chat cannot use the standalone candidate aggregator")
    if registry is None:
        runtime = ModelRuntime.load(run_dir)
    elif isinstance(registry, (PilotHead, Evolution)):
        # Never pass an unverified registry or an automatic recovery target to load_active.
        runtime = None
    else:
        try:
            runtime = ModelRuntime.load_active(registry, registry.read()["active"])
        except (OSError, ValueError, RuntimeError, KeyError):
            runtime = None
    if not evolution_dir and any(value is not None for value in connection_values) and not all(value is not None for value in connection_values):
        raise ValueError("dashboard Holochain mode requires identity path, admin/app URLs, and app token file")
    service = None
    if evolution_dir or all(value is not None for value in connection_values):
        if not 1 <= training_steps <= 10_000 or not 1 <= training_threads <= 8:
            raise ValueError("dashboard training steps must be 1..10000 and CPU threads must be 1..8")
        service = ContributionService(
            base_run=run_dir,
            dataset_dir=dataset_dir,
            identity_path=identity_path,  # type: ignore[arg-type]
            admin_url=admin_url,
            app_url=app_url,
            token_file=app_token_file,
            role_name=role_name,
            output_dir=contribution_output_dir,
            shared_dir=shared_dir,
            agent_name=agent_name,
            steps=training_steps,
            num_threads=training_threads,
            conductor_passphrase_file=conductor_passphrase_file,
            app_id=app_id,
            aggregation_dataset=aggregation_dataset,
            aggregation_agents=aggregation_agents,
            aggregation_output=aggregation_output,
            model_registry=registry,
            internet_education=internet_education,
            book_discovery=book_discovery,
        )
    server = LocalHTTPServer(
        port, runtime, network_status_file, service, registry, language_progress_dir,
        curriculum_ledger, curriculum_participant_id,
    )
    if rollback_evolution:
        # A failed bind must not roll back an already running dashboard.
        try:
            registry.rollback()
        except Exception:
            server.server_close()
            raise
    if isinstance(registry, Evolution) and app_token_file is not None:
        from .evolution_generation import restore_receipt
        restore_receipt(registry, service.shared_dir)
    print(f"Velveteen dashboard: http://127.0.0.1:{port}", flush=True)
    if isinstance(registry, (PilotHead, Evolution)):
        try:
            runtime = server.runtime
        except ValueError:
            pass
    print("Local API: http://127.0.0.1:{}/api".format(port), flush=True)
    if runtime:
        print(f"Checkpoint: {runtime.metadata.get('checkpoint_id')} (step {runtime.metadata.get('step')})", flush=True)
    else:
        print("Awaiting a verified model checkpoint.", flush=True)
    print("Listening on loopback only. Press Ctrl-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Velveteen local server.", flush=True)
    finally:
        server.server_close()


class ParallelHandler(LocalRequestHandler):
    """The isolated desktop UI. Only the Holochain wire accepts participant traffic."""

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if not self._host_is_local() or not self._origin_is_local():
            return self._send_error_json(403, "local_only", "Local desktop only.")
        path = urlsplit(self.path).path
        if path == "/api/health":
            return self._send_json(200, {"status": "ready", "parallel": True})
        if path == "/api/pool":
            return self._send_json(200, self.server.pool.status())
        if path == "/api/training":
            return self._send_json(200, {"job": self.server.pool.job})
        assets = {"/": ("parallel.html", "text/html"), "/parallel.css": ("parallel.css", "text/css"),
                  "/parallel.js": ("parallel.js", "text/javascript")}
        if path not in assets:
            return self._send_error_json(404, "not_found", "Unknown page.")
        name, mime = assets[path]
        data = (Path(__file__).parent / "static" / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if not self._host_is_local() or not self._origin_is_local():
            return self._send_error_json(403, "local_only", "Local desktop only.")
        path = urlsplit(self.path).path
        if path not in {"/api/pool/refresh", "/api/pool/memory", "/api/pool/storage",
                        "/api/pool/retention", "/api/training", "/api/training/stop", "/api/chat"}:
            return self._send_error_json(404, "not_found", "Unknown desktop action.")
        try:
            result = self.server.pool.post(path, self._read_json())
        except RequestError as exc:
            self.close_connection = True
            return self._send_error_json(exc.status, exc.code, exc.message)
        except (ValueError, RuntimeError, OSError, TypeError, KeyError) as exc:
            return self._send_error_json(409, "unavailable", str(exc))
        return self._send_json(200, result)


def serve_parallel(pool, port):
    with ThreadingHTTPServer(("127.0.0.1", port), ParallelHandler) as server:
        server.pool = pool
        print(f"Velveteen dashboard: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
