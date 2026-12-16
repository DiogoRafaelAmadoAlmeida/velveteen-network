"""Authenticated, resumable Safetensors pulls through the existing Holochain zome."""
import base64
import hashlib
import json
import os
import threading
import time
from pathlib import Path

from .checkpoint import file_sha256
from .checkpoint_sync import CHUNK_BYTES, HEX, CheckpointSync, _sync_directory
from .dataset import sha256_bytes
from .enrollment import digest
from .generations import _id

PAYLOAD = "payload.safetensors"


class ParallelTransfer(CheckpointSync):
    """Reuse the checkpoint signal protocol with an immutable, signed content reference.

    Callers verify the provider's profile and approval or assignment before fetch.
    Serving is limited to the configured per-content Holochain agents.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.permissions = {}
        self.received = 0
        self.stop = threading.Event()
        self.listener = None
        self.threads = []

    def start(self, client):
        if self.listener is not None:
            raise RuntimeError("signal listener already started")
        self.listener = client.start_transfer_signal_listener()

        def dispatch():
            for line in self.listener.stdout:
                if self.stop.is_set():
                    break
                try:
                    event = json.loads(line)
                    if isinstance(event, dict) and event.get("event") == "checkpoint":
                        self.handle(event)
                except (ValueError, RecursionError):
                    continue

        self.threads = self.start_provider(client, self.stop)
        self.threads.append(threading.Thread(target=dispatch, daemon=True))
        self.threads[-1].start()

    def close(self):
        self.stop.set()
        if self.listener is not None:
            self.listener.terminate()
            self.listener.wait(timeout=15)
            for thread in self.threads:
                thread.join(timeout=2)
            self.listener.stdout.close()

    def handle(self, event):
        message = event.get("message")
        if not isinstance(message, dict) or not _id(message.get("model_id")):
            return
        if message.get("kind") in ("inventory", "chunk_request"):
            allowed = self.permissions.get(message["model_id"])
            if allowed is not None and event.get("from_agent") not in allowed:
                return
        super().handle(event)

    def offer(self, source, recipients):
        source = Path(source)
        if (source.is_symlink() or not source.is_file() or not 1 <= source.stat().st_size <= self.limit
                or not recipients or len(recipients) > 128):
            raise ValueError("invalid or oversized authorized payload")
        whole, hashes = hashlib.sha256(), []
        with source.open("rb") as stream:
            for data in iter(lambda: stream.read(CHUNK_BYTES), b""):
                whole.update(data)
                hashes.append(sha256_bytes(data))
        inventory = {"size": source.stat().st_size, "sha256": whole.hexdigest(), "chunks": hashes}
        target = digest(["velveteen-artifact-v5", inventory])
        # A busy review panel can serve several nodes per parent. Bound this
        # index separately and fail closed for an evicted or unknown artifact.
        if target not in self.permissions and len(self.permissions) >= self.retention:
            self.release(next(iter(self.permissions)))
        self.permissions[target] = self.permissions.get(target, frozenset()).union(recipients)
        self.authorized.update(recipients)
        self.served[target] = {"paths": {PAYLOAD: source}, "inventory": {PAYLOAD: inventory}}
        return {"id": target, "bytes": inventory["size"], "sha256": inventory["sha256"]}

    def release(self, target):
        if target in self.permissions:
            self.served.pop(target, None)
            self.permissions.pop(target)

    def fetch(self, client, peer, reference):
        """One bounded pull. Reuse checked local chunks after a restart or provider change."""
        target, size, expected = (reference[k] for k in ("id", "bytes", "sha256"))
        if (not _id(target) or type(size) is not int or not 1 <= size <= self.limit
                or not isinstance(expected, str) or not HEX.fullmatch(expected)):
            raise ValueError("invalid transfer reference")
        path = self.directory / target[7:]
        if path.is_symlink():
            raise ValueError("unsafe transfer target")
        if path.is_file() and path.stat().st_size == size and file_sha256(path) == expected:
            return path
        raw = self._pull(client, peer, target, "inventory")
        if not raw:
            raise FileNotFoundError("provider does not have this artifact")
        inventory = json.loads(raw)[PAYLOAD]
        if (digest(["velveteen-artifact-v5", inventory]) != target
                or inventory["sha256"] != expected or inventory["size"] != size
                or not isinstance(inventory["chunks"], list)
                or len(inventory["chunks"]) != (size+CHUNK_BYTES-1)//CHUNK_BYTES
                or not all(isinstance(h, str) and HEX.fullmatch(h) for h in inventory["chunks"])):
            raise ValueError("incompatible transfer inventory")
        staged = path.with_suffix(".partial")
        if staged.is_symlink() or self._usage() + size - (staged.stat().st_size if staged.exists() else 0) > self.storage:
            raise ValueError("partial transfer exceeds local storage allowance")
        started, used = time.monotonic(), 0
        with staged.open("r+b" if staged.exists() else "w+b") as output:
            for i, wanted in enumerate(inventory["chunks"]):
                offset = i * CHUNK_BYTES
                length = min(CHUNK_BYTES, size-offset)
                output.seek(offset)
                old = output.read(length)
                if len(old) == length and sha256_bytes(old) == wanted:
                    continue
                data = base64.b64decode(self._pull(client, peer, target, "chunk_request",
                                                    json.dumps([PAYLOAD, i])), validate=True)
                if len(data) != length or sha256_bytes(data) != wanted:
                    raise ValueError("corrupt transfer chunk")
                output.seek(offset)
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
                used += length
                self.received += length
                time.sleep(max(0, used/self.rate - (time.monotonic()-started)))
            output.truncate(size)
        if file_sha256(staged) != expected:
            raise ValueError("incorrect payload digest")
        staged.replace(path)
        _sync_directory(path.parent)
        return path
