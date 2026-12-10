from __future__ import annotations

import json
import math
import secrets
import threading
import time
import unicodedata
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import torch

from .checkpoint import load_checkpoint, read_checkpoint_metadata
from .config import ModelConfig
from .model import VelveteenLM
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


@dataclass
class ModelRuntime:
    model: VelveteenLM
    tokenizer: ByteBPETokenizer
    metadata: dict[str, Any]
    generation_lock: threading.Lock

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
        return cls(model, tokenizer, metadata, threading.Lock())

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
        cleaned = "".join(
            char if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cs"} else "�"
            for char in continuation
        )
        return cleaned, actual_seed, min(len(prompt_ids), self.model.config.context_length)


class LocalHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, port: int, runtime: ModelRuntime, network_status_file: Path) -> None:
        self.runtime = runtime
        self.network_status_file = network_status_file.expanduser()
        super().__init__(("127.0.0.1", port), LocalRequestHandler)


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
                    or not isinstance(checkpoint_id, str)
                    or not checkpoint_id.startswith("sha256:") or len(checkpoint_id) != 71):
                return offline
            if valid_until <= int(time.time()):
                return {
                    **offline,
                    "status": "stale",
                    "updated_at_unix_seconds": updated,
                    "checkpoint_id": checkpoint_id,
                }
            return {
                "status": "online",
                "connected_nodes": count,
                "checkpoint_id": checkpoint_id,
                "updated_at_unix_seconds": updated,
            }
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return offline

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
                    {"method": "GET", "path": "/api/health", "description": "Model, checkpoint, and connected-node status"},
                    {"method": "POST", "path": "/api/chat", "description": "Generate a reply from a message and recent transcript"},
                    {"method": "POST", "path": "/api/generate", "description": "Generate text from a raw prompt"},
                ],
                "limits": {
                    "request_bytes": MAX_BODY_BYTES,
                    "message_characters": MAX_MESSAGE_CHARS,
                    "history_messages": MAX_HISTORY_MESSAGES,
                    "generated_tokens": MAX_GENERATED_TOKENS,
                },
            })
            return
        if path == "/api/health":
            self._send_json(200, {
                "status": "ready",
                "checkpoint_id": self.runtime.metadata.get("checkpoint_id"),
                "step": self.runtime.metadata.get("step"),
                "dataset_id": self.runtime.metadata.get("dataset_id"),
                "network": self._network_status(),
                "model": {
                    "architecture": self.runtime.model.config.architecture_version,
                    "context_length": self.runtime.model.config.context_length,
                    "vocab_size": self.runtime.model.config.vocab_size,
                    "parameters": self.runtime.model.parameter_count(),
                },
            })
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

    def _generation_options(self, body: dict[str, Any]) -> dict[str, Any]:
        top_k_value = body.get("top_k", 40)
        if top_k_value is None:
            top_k = None
        else:
            top_k = self._integer(
                top_k_value,
                "top_k",
                40,
                1,
                self.runtime.model.config.vocab_size,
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

    def _generate_response(self, prompt: str, body: dict[str, Any]) -> dict[str, Any]:
        options = self._generation_options(body)
        text, seed, context_tokens = self.runtime.generate(prompt, **options)
        return {
            "text": text,
            "seed": seed,
            "checkpoint_id": self.runtime.metadata.get("checkpoint_id"),
            "context_tokens": context_tokens,
            "context_length": self.runtime.model.config.context_length,
        }

    def do_POST(self) -> None:
        if not self._host_is_local() or not self._origin_is_local():
            self._send_error_json(403, "local_only", "This service accepts local browser connections only.")
            return
        path = urlsplit(self.path).path
        if path not in {"/api/chat", "/api/generate"}:
            self._send_error_json(404, "not_found", "No local API route matches this path.")
            return
        try:
            body = self._read_json()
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
            labels = {"user": "User", "assistant": "Velveteen"}
            prompt_lines: list[str] = []
            total_chars = len(message)
            for item in history:
                if not isinstance(item, dict) or item.get("role") not in labels:
                    raise RequestError(400, "invalid_history", "Each history item needs role user or assistant and string content.")
                content = item.get("content")
                if not isinstance(content, str) or len(content) > MAX_MESSAGE_CHARS:
                    raise RequestError(400, "invalid_history", f"Each history message must be a string of at most {MAX_MESSAGE_CHARS} characters.")
                total_chars += len(content)
                prompt_lines.append(f"{labels[item['role']]}: {content}")
            if total_chars > MAX_HISTORY_CHARS:
                raise RequestError(400, "history_too_long", f"Combined chat text is limited to {MAX_HISTORY_CHARS} characters.")
            prompt_lines.extend((f"User: {message}", "Velveteen:"))
            result = self._generate_response("\n".join(prompt_lines), body)
            self._send_json(200, {
                "reply": result["text"],
                "seed": result["seed"],
                "checkpoint_id": result["checkpoint_id"],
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


def serve(
    run_dir: Path,
    port: int = 8000,
    network_status_file: Path = DEFAULT_NETWORK_STATUS_FILE,
) -> None:
    if not 1 <= port <= 65_535:
        raise ValueError("port must be between 1 and 65535")
    runtime = ModelRuntime.load(run_dir)
    server = LocalHTTPServer(port, runtime, network_status_file)
    print(f"Velveteen dashboard: http://127.0.0.1:{port}", flush=True)
    print("Local API: http://127.0.0.1:{}/api".format(port), flush=True)
    print(f"Checkpoint: {runtime.metadata.get('checkpoint_id')} (step {runtime.metadata.get('step')})", flush=True)
    print("Listening on loopback only. Press Ctrl-C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Velveteen local server.", flush=True)
    finally:
        server.server_close()
