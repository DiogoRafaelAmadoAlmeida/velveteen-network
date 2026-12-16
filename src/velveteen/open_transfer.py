"""Private per-parent payload index for the opt-in Holochain prefix protocol.

The only transport is the original authenticated checkpoint signal. The index
is a temporary local cache, never an enrollment source or a shared database.
A restart requires fresh verification of readers before serving any content.
"""
from collections import OrderedDict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import queue
import secrets
import sqlite3
from tempfile import TemporaryDirectory
import threading
import time

from .authority import BALLOT
from .checkpoint_sync import CHUNK_BYTES, HEX, REQUEST_ID
from .coordination import topic
from .dataset import canonical_json, sha256_bytes
from .enrollment import digest, signer
from .generations import _id
from .parallel_network import DOMAIN
from .parallel_transfer import ParallelTransfer, PAYLOAD

CONTROL_QUERY = "velveteen-public-control-v1"
CONTROL_BYTES = 16384
HINT_LIMIT = 64
HINT_TTL = 300
HINT_TIMEOUT = 2.0
CHECKPOINT_CACHE = 128


def _control_record(address, value):
    """Only public signed envelopes. Callers still verify author binding and committee roles."""
    if not (_id(address) and isinstance(value, dict) and len(canonical_json(value)) <= CONTROL_BYTES):
        raise ValueError("invalid or oversized public control record")
    if set(value) == {"body", "signature"}:
        body = value["body"]
        if not isinstance(body, dict) or set(body) != {"at", "value"} or body["at"] != address:
            raise ValueError("misdirected control message")
        signer(value["signature"], DOMAIN, body)
    elif {"ballot", "result"} <= value.keys() <= {"ballot", "result", "reference", "evidence", "root_certificate"}:
        ballot = value["ballot"]
        if not isinstance(ballot, dict) or set(ballot) != {"statement", "signature"}:
            raise ValueError("malformed public ballot")
        statement = ballot["statement"]
        if (not isinstance(statement, dict) or statement.get("result") != digest(value["result"])
                or not {"policy", "parent", "kind", "slot"} <= statement.keys()
                or topic(DOMAIN, statement["policy"], statement["parent"], statement["kind"],
                         statement["slot"]) != address):
            raise ValueError("misdirected or inconsistent public ballot")
        signer(ballot["signature"], BALLOT, statement)
    else:
        raise ValueError("expected a signed control message or ballot")
    return value


class _ServingIndex(OrderedDict):
    """Retain checkpoints in memory. Look up individual local sums on demand."""

    def __init__(self, lookup):
        super().__init__()
        self.lookup = lookup

    def __missing__(self, target):
        return self.lookup(target)

    def get(self, target, default=None):
        try:
            return self[target]
        except KeyError:
            return default


def _bounded(value):
    return isinstance(value, str) and 0 < len(value) <= 256 and len(value.encode()) <= 256


def _readers(agents):
    if (not isinstance(agents, (set, frozenset, tuple, list)) or not 1 <= len(agents) <= 128
            or not all(_bounded(agent) for agent in agents)):
        raise ValueError("invalid or oversized authorized reader page")
    return frozenset(agents)


class OpenTransfer(ParallelTransfer):
    """One local device. Each grant comes from an already verified Holochain binding."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = threading.RLock()
        self._downloads = threading.Lock()
        self._receiving = threading.local()
        self._verifier = self._ticket = None
        # A long sweep of new admissions must not evict in-progress transfers.
        self._admissions = OrderedDict()
        self._pulls = OrderedDict()
        self._epoch = self._external = 0
        self._credit, self._time = 8, time.monotonic()
        self._hints = OrderedDict()
        self._hint_lock = threading.Lock()
        self._hint_requests = queue.Queue(4)
        self._hint_senders = threading.BoundedSemaphore(4)
        self._hint_waiters = threading.BoundedSemaphore(4)
        self._hint_credit, self._hint_time = 8, time.monotonic()
        self._scratch = TemporaryDirectory(prefix=".open-", dir=self.directory)
        self._path = Path(self._scratch.name) / "grants.sqlite"
        self._db = sqlite3.connect(self._path, check_same_thread=False)
        self._db.execute("PRAGMA page_size=4096")
        self._page = self._db.execute("PRAGMA page_size").fetchone()[0]
        # Bound both resident SQLite pages and growth of the temporary index.
        pages = min(self.storage // 4, 64 * 1024**2) // self._page
        self._db.executescript(f"""
            PRAGMA cache_size=-512;
            PRAGMA max_page_count={pages};
            PRAGMA auto_vacuum=FULL;
            CREATE TABLE artifacts (target TEXT PRIMARY KEY, source TEXT, inventory BLOB) WITHOUT ROWID;
            CREATE TABLE sources (target TEXT, source TEXT, charge INTEGER, PRIMARY KEY (target, source))
                WITHOUT ROWID;
            CREATE INDEX source_path ON sources(source);
            CREATE TABLE permits (target TEXT, sender TEXT, PRIMARY KEY (target, sender)) WITHOUT ROWID;
            CREATE TABLE downloads (target TEXT PRIMARY KEY, complete INTEGER, partial INTEGER) WITHOUT ROWID;
        """)
        self.served = _ServingIndex(self._artifact)

    def remember_control(self, address, value):
        """Cache only this actor's already-published DHT row, never a row received as a hint."""
        record = _control_record(address, value)
        payload = canonical_json(dict(domain=CONTROL_QUERY, address=address, record=record)).decode()
        with self._hint_lock:
            self._hints[address] = (time.monotonic() + HINT_TTL, payload)
            self._hints.move_to_end(address)
            if len(self._hints) > HINT_LIMIT:
                self._hints.popitem(last=False)

    def handle(self, event):
        message = event.get("message")
        if (not isinstance(message, dict) or message.get("kind") not in ("inventory", "chunk_request")
                or message.get("payload") != CONTROL_QUERY):
            return super().handle(event)
        # This reserved query never enters a checkpoint, ticket or artifact lookup,
        # even if a hostile sender uses a real model ID as its control address.
        sender, target = event.get("from_agent"), message.get("model_id")
        request = message.get("request_id")
        if (not self.provide or message["kind"] != "inventory" or not _bounded(sender) or not _id(target)
                or not isinstance(request, str) or not REQUEST_ID.fullmatch(request)):
            return
        with self._hint_lock:
            now = time.monotonic()
            self._hint_credit = min(8, self._hint_credit + 4 * (now - self._hint_time))
            self._hint_time = now
            if self._hint_credit < 1:
                return
            self._hint_credit -= 1
        try:
            self._hint_requests.put_nowait((sender, target, request))
        except queue.Full:
            pass  # Hints are optional. Never block the signal listener.

    def start_provider(self, client, stop):
        workers = super().start_provider(client, stop)

        def serve_hints():
            while not stop.is_set():
                try:
                    sender, address, request = self._hint_requests.get(timeout=.25)
                except queue.Empty:
                    continue
                if not self.requests.empty():
                    continue
                with self._hint_lock:
                    expires, raw = self._hints.get(address, (0, ""))
                    if expires <= time.monotonic():
                        self._hints.pop(address, None)
                        raw = ""
                try:
                    self._send(client, sender, address, request, "inventory_response", raw)
                except (OSError, RuntimeError, ValueError, TypeError, KeyError):
                    continue

        worker = threading.Thread(target=serve_hints, name="velveteen-public-hints", daemon=True)
        worker.start()
        return [*workers, worker]

    def control_hint(self, client, peer, address):
        """Pull one public hint from a bound Holochain author within a short overall deadline."""
        if not _bounded(peer) or not _id(address):
            raise ValueError("invalid control hint address or peer")
        if self.stop.is_set() or not self._hint_waiters.acquire(blocking=False):
            return None
        request, response = secrets.token_hex(16), queue.Queue(1)
        deadline = time.monotonic() + HINT_TIMEOUT

        def send():
            try:
                self._send(client, peer, address, request, "inventory", CONTROL_QUERY)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError):
                try:
                    response.put_nowait("")
                except queue.Full:
                    pass
            finally:
                self._hint_senders.release()

        try:
            if not self._hint_senders.acquire(blocking=False):
                return None
            with self.guard:
                self.pending[request] = (peer, address, "inventory_response", response)
            # A busy local conductor call may itself outlive the hint deadline.
            # Bound senders separately from pending replies to avoid thread growth.
            try:
                threading.Thread(target=send, name="velveteen-hint-pull", daemon=True).start()
            except RuntimeError:
                self._hint_senders.release()
                return None
            raw = response.get(timeout=max(0, deadline - time.monotonic()))
            if not raw or len(raw.encode()) > CONTROL_BYTES + 256:
                return None
            envelope = json.loads(raw)
            if (not isinstance(envelope, dict) or set(envelope) != {"domain", "address", "record"}
                    or envelope["domain"] != CONTROL_QUERY or envelope["address"] != address
                    or canonical_json(envelope).decode() != raw):
                return None
            return _control_record(address, envelope["record"])
        except (queue.Empty, KeyError, TypeError, ValueError, RecursionError, OverflowError):
            return None
        finally:
            with self.guard:
                self.pending.pop(request, None)
            self._hint_waiters.release()

    def _usage(self):
        # Stream large content-addressed directories without a list of all filenames.
        def used(folder):
            total = 0
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            total += used(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except FileNotFoundError:
                        continue
            return total

        with self._lock:
            return used(self.directory) + self._external

    @contextmanager
    def _write(self, extra=0):
        with self._lock:
            try:
                with self._db:
                    yield
                    # A transaction's new pages may not yet be visible in stat().
                    size = self._page * self._db.execute("PRAGMA page_count").fetchone()[0]
                    growth = max(0, size - self._path.stat().st_size)
                    if self._usage() + extra + growth > self.storage:
                        raise ValueError("open transfer storage limit reached")
                self._external += extra
            except sqlite3.Error as exc:
                raise ValueError("open transfer index unavailable or full") from exc

    def offer(self, source, recipients):
        recipients = _readers(recipients)
        source = Path(source).absolute()
        if source.is_symlink() or not source.is_file() or not 1 <= source.stat().st_size <= self.limit:
            raise ValueError("invalid or oversized authorized payload")
        size = source.stat().st_size
        whole, hashes = hashlib.sha256(), []
        with source.open("rb") as stream:
            for data in iter(lambda: stream.read(CHUNK_BYTES), b""):
                whole.update(data)
                hashes.append(sha256_bytes(data))
                if len(hashes) > (size + CHUNK_BYTES - 1) // CHUNK_BYTES:
                    raise ValueError("payload grew during indexing")
        if source.stat().st_size != size:
            raise ValueError("payload changed during indexing")
        inventory = {"size": size, "sha256": whole.hexdigest(), "chunks": hashes}
        target = digest(["velveteen-artifact-v5", inventory])
        charge = 0 if source.resolve().is_relative_to(self.directory) else size
        with self._lock:
            # Equal excluded-page sums may exist at many paths. Charge every physical
            # source once, even though its content reference and permissions are shared.
            old = self._db.execute("SELECT 1 FROM sources WHERE target=? AND source=?",
                                   (target, str(source))).fetchone()
            with self._write(0 if old else charge):
                self._db.execute("INSERT OR IGNORE INTO sources VALUES (?,?,?)", (target, str(source), charge))
                self._db.execute("INSERT OR REPLACE INTO artifacts VALUES (?,?,?)",
                                 (target, str(source), canonical_json(inventory)))
                self._db.executemany("INSERT OR IGNORE INTO permits VALUES (?,?)",
                                     ((target, sender) for sender in recipients))
        return {"id": target, "bytes": size, "sha256": inventory["sha256"]}

    def _artifact(self, target):
        with self._lock:
            row = self._db.execute("SELECT source, inventory FROM artifacts WHERE target=?", (target,)).fetchone()
        if not row:
            raise KeyError(target)
        source = Path(row[0])
        if source.is_symlink() or not source.is_file():
            raise FileNotFoundError("offered payload unavailable")
        return {"paths": {PAYLOAD: source}, "inventory": {PAYLOAD: json.loads(row[1])}}

    def retire_source(self, path):
        """Forget just this local path. Identical alternate sources share the content's readers."""
        name = str(Path(path).absolute())
        with self._lock:
            released = 0
            with self._db:
                while row := self._db.execute("SELECT target, charge FROM sources WHERE source=? LIMIT 1",
                                              (name,)).fetchone():
                    target, charge = row
                    self._db.execute("DELETE FROM sources WHERE target=? AND source=?", (target, name))
                    alternate = self._db.execute("SELECT source FROM sources WHERE target=? LIMIT 1",
                                                 (target,)).fetchone()
                    if alternate:
                        self._db.execute("UPDATE artifacts SET source=? WHERE target=? AND source=?",
                                         (alternate[0], target, name))
                    else:
                        self._db.execute("DELETE FROM permits WHERE target=?", (target,))
                        self._db.execute("DELETE FROM artifacts WHERE target=?", (target,))
                    released += charge
            self._external -= released

    def release(self, target):
        with self._lock:
            charge, = self._db.execute("SELECT SUM(charge) FROM sources WHERE target=?", (target,)).fetchone()
            if charge is not None:
                with self._db:
                    self._db.execute("DELETE FROM permits WHERE target=?", (target,))
                    self._db.execute("DELETE FROM artifacts WHERE target=?", (target,))
                    self._db.execute("DELETE FROM sources WHERE target=?", (target,))
                self._external -= charge

    @staticmethod
    def _remember_reader(cache, key):
        cache[key] = None
        cache.move_to_end(key)
        if len(cache) > CHECKPOINT_CACHE:
            cache.popitem(last=False)

    def allow_checkpoint(self, agents):
        """Cache recently verified Holochain authors. Evicted authors must present a ticket."""
        agents = _readers(agents)
        with self._lock:
            for sender in sorted(agents):
                self._remember_reader(self._admissions, sender)

    def set_verifier(self, callback):
        """Verify an opaque ticket bound to (Holochain author, advertised model ID)."""
        if callback is not None and not callable(callback):
            raise ValueError("invalid ticket verifier")
        with self._lock:
            self._verifier = callback
            self._pulls.clear()
            self._epoch += 1

    def set_ticket(self, ticket):
        if ticket is not None and (not _bounded(ticket) or ticket == CONTROL_QUERY):
            raise ValueError("checkpoint ticket exceeds the Holochain inventory limit")
        self._ticket = ticket

    def _pull(self, client, peer, target, kind, payload=""):
        if (kind == "inventory" and not payload and self._ticket
                and not getattr(self._receiving, "artifact", False)):
            payload = self._ticket
        return super()._pull(client, peer, target, kind, payload)

    def fetch(self, client, peer, reference):
        target, size, expected = (reference[k] for k in ("id", "bytes", "sha256"))
        if (not _id(target) or type(size) is not int or not 1 <= size <= self.limit
                or not isinstance(expected, str) or not HEX.fullmatch(expected)):
            raise ValueError("invalid transfer reference")
        with self._downloads:
            with self._write():
                self._db.execute("INSERT OR IGNORE INTO downloads VALUES (?,0,0)", (target,))
            staged = self.directory / (target[7:] + ".partial")
            before = staged.stat().st_mtime_ns if staged.is_file() and not staged.is_symlink() else None
            self._receiving.artifact = True
            complete = False
            try:
                path = super().fetch(client, peer, reference)
                complete = True
                return path
            finally:
                self._receiving.artifact = False
                partial = staged.is_file() and not staged.is_symlink() and staged.stat().st_mtime_ns != before
                with self._lock, self._db:
                    self._db.execute("UPDATE downloads SET complete=max(complete,?), partial=max(partial,?) "
                                     "WHERE target=?", (complete, partial, target))

    def _granted(self, sender, target):
        if target in self.served:
            key = (target, sender)
            if sender not in self._admissions and key not in self._pulls:
                return False
            # Pin this specific transfer while the request is queued. Renew only
            # on use. A cache miss never gives an unknown sender access to chunks.
            self._remember_reader(self._pulls, key)
            return True
        return self._db.execute("SELECT 1 FROM permits WHERE target=? AND sender=?",
                                (target, sender)).fetchone() is not None

    def _permitted(self, sender, target, kind, payload):
        """Cheap first check. Never look up remote enrollment in the signal listener."""
        if not _bounded(sender) or payload == CONTROL_QUERY:
            return False
        with self._lock:
            if self._granted(sender, target):
                return True
            if (kind != "inventory" or target not in self.served or self._verifier is None
                    or not _bounded(payload)):
                return False
            # Bound expensive ticket validation globally, even for many distinct authors.
            now = time.monotonic()
            self._credit = min(8, self._credit + 4 * (now - self._time))
            self._time = now
            if self._credit < 1:
                return False
            self._credit -= 1
            return True

    def _available(self, sender, target, kind, payload):
        """Recheck grants after dequeue. Tickets authorize one checkpoint, never a sum."""
        if payload == CONTROL_QUERY:
            raise PermissionError("control queries cannot authorize private content")
        with self._lock:
            if self._granted(sender, target):
                return self.served[target]
            callback, epoch = self._verifier, self._epoch
            if not (callback and kind == "inventory" and target in self.served and _bounded(payload)):
                raise PermissionError("no content grant")
        if callback(sender, target, payload) is not True:
            raise PermissionError("invalid checkpoint ticket")
        with self._lock:
            if epoch != self._epoch or target not in self.served:
                raise PermissionError("expired checkpoint request")
            self._remember_reader(self._pulls, (target, sender))
            return self.served[target]

    def _discard_downloads(self):
        # Walk the index one row at a time. Never glob and delete unrelated cache
        # files or use a failed reference as authority to unlink an existing file.
        after = ""
        while row := self._db.execute("SELECT target, complete, partial FROM downloads "
                                      "WHERE target>? ORDER BY target LIMIT 1", (after,)).fetchone():
            after, complete, partial = row
            if not _id(after):
                raise ValueError("invalid cached artifact key")
            path = self.directory / after[7:]
            protected = False
            for file, tracked in ((path, complete), (path.with_suffix(".partial"), partial)):
                if not tracked:
                    continue
                if self._db.execute("SELECT 1 FROM sources WHERE source=?", (str(file),)).fetchone():
                    protected = True
                elif not file.is_symlink() and file.is_file():
                    file.unlink(missing_ok=True)
            if not protected:
                self._db.execute("DELETE FROM downloads WHERE target=?", (after,))

    def discard_downloads(self):
        """Free transient inbound bytes, preserving local offers, grants and checkpoints."""
        with self._downloads, self._lock, self._db:
            self._discard_downloads()

    def finish_parent(self, *, keep_checkpoints=True):
        """Release one completed parent. Caller owns the source files and installed checkpoints."""
        with self._downloads, self._lock:
            with self._db:
                self._discard_downloads()
                for table in ("permits", "artifacts", "sources"):
                    self._db.execute(f"DELETE FROM {table}")
                if not keep_checkpoints:
                    self._epoch += 1
                    self._admissions.clear()
                    self._pulls.clear()
            self._external = 0

    def close(self):
        try:
            super().close()
        finally:
            with self._lock:
                self._db.close()
                self._scratch.cleanup()
