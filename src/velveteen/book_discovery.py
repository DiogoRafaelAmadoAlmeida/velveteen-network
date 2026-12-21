"""Consent-scoped local discovery. Catalog rows are hints, never training authorization."""
from __future__ import annotations

import csv
import gzip
import io
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import time
import unicodedata
import zlib
from contextlib import closing

from . import enrollment as en, language_data as source
from .dataset import PreparedDataset, canonical_json, sha256_bytes
from .identity import load_identity
from .internet_learning import ReaderRotation
from .tokenizer import ByteBPETokenizer

DOMAIN = "velveteen-discovered-edition-v1"
RECHECK_DOMAIN = "velveteen-reverified-edition-v1"
REFRESH = 86400
MAX_CATALOG = 48 * 1024**2
MAX_ROWS = 200000
CACHE_COUNT = 5
MAX_PREPARED = 1024**2
SPACING = 2
BATCH = 5


def _check(cancel):
    if cancel.is_set():
        raise InterruptedError


def candidates(compressed, cancel):
    """Bound expansion before CSV parsing. Only positive numeric IDs leave this filter."""
    _check(cancel)
    content = bytearray()
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
            while block := stream.read(65536):
                _check(cancel)
                content.extend(block)
                if len(content) > MAX_CATALOG:
                    raise ValueError("book index is too large")
        rows = csv.DictReader(io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline=""),
                              strict=True)
        if rows.fieldnames != ["Text#", "Type", "Issued", "Title", "Language", "Authors",
                               "Subjects", "LoCC", "Bookshelves"]:
            raise ValueError("unrecognized book index")
        eligible = set()
        for index, row in enumerate(rows):
            _check(cancel)
            if index >= MAX_ROWS or None in row or None in row.values():
                raise ValueError("unexpected book index dimensions")
            if row["Type"] != "Text" or row["Language"] != "en":
                continue
            author = row["Authors"]
            death = re.search(r"-(\d{4})$", author)
            if not death or ";" in author or not 1 <= int(death[1]) < 1930:
                continue
            if not re.search(r"fiction|stories|fairy tales|folklore|fables|legends|children.s literature",
                             row["Subjects"] + " " + row["Bookshelves"], re.I):
                continue
            if not row["Title"].strip() or source.reserved_book(row["Title"], author):
                continue
            try:
                eligible.add(source.discovery_id("pg-book-" + row["Text#"]))
            except ValueError:
                continue
    except (gzip.BadGzipFile, EOFError, zlib.error, csv.Error) as exc:
        raise ValueError("invalid compressed book index") from exc
    if not eligible:
        raise ValueError("empty book index")
    return eligible


def _book(data):
    m = data.manifest
    return dict(source_id=m["source_id"], title=m["source"], author=m["author"],
                dataset_id=m["dataset_id"], sha256=m["raw_sha256"], bytes=m["raw_bytes"])


def _database(root, *, readonly=False):
    path = Path(root) / "books.sqlite3"
    if any(Path(str(path) + suffix).is_symlink() for suffix in ("", "-journal", "-wal", "-shm")):
        raise ValueError("unsafe book workspace")
    db = (sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) if readonly
          else sqlite3.connect(path))
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def admission(root, data, agent):
    """Only this learner's signed acquisition can admit an exact prepared edition."""
    book = _book(data)
    number = source.discovery_id(book["source_id"])
    with closing(_database(root, readonly=True)) as db:
        row = db.execute("SELECT proof FROM editions WHERE id=?", (number,)).fetchone()
        if not row:
            raise ValueError("missing local book receipt")
        try:
            signer = en.signer(row[0], DOMAIN, book)
        except ValueError:
            # RDF metadata can change while the edition stays identical. Only a
            # fresh acquisition can issue a receipt tied to the original proof.
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='book_rechecks'").fetchone():
                raise
            extra = db.execute("SELECT proof FROM book_rechecks WHERE id=? AND dataset=?",
                               (number, book["dataset_id"])).fetchone()
            if not extra:
                raise
            signer = en.signer(extra[0], RECHECK_DOMAIN, dict(original=row[0], book=book))
        if signer != agent:
            raise ValueError("invalid local book receipt")
    return book


def _fingerprint(title):
    normalized = unicodedata.normalize("NFKC", title).casefold()
    return "".join(re.findall(r"[^\W_]+", normalized))


class BookDiscovery:
    """One local worker under the existing evolution owner lock.

    The small schedule and receipts survive cache eviction. Autocommit is off.
    Never hold a SQLite transaction across a network request or model training.
    """
    # The shared decoder's queue has its own crash recovery for individual windows.
    recover_first_attempt = True

    def __init__(self, head):
        self.head = head
        self.current = None
        self.next_request = self.retry = self.refresh_retry = 0
        self.delay = 10
        self.started = False
        self.warning = ""
        self.legacy = ReaderRotation(head.root)
        self.old_rounds = sum(self.legacy.rounds.values())
        self.holdouts = head.material()[1]
        self.tokenizer = ByteBPETokenizer.load(head.seed_run / "tokenizer.json")
        self.context = head.seed["architecture"]["context_length"]
        self.db = _database(head.root)
        try:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS schedule(
                    id INTEGER PRIMARY KEY, priority INTEGER NOT NULL, skipped INTEGER DEFAULT 0);
                CREATE TABLE IF NOT EXISTS editions(
                    id INTEGER PRIMARY KEY, title TEXT UNIQUE, digest TEXT UNIQUE, body TEXT UNIQUE,
                    proof TEXT NOT NULL, attempts INTEGER DEFAULT 0, last_read INTEGER DEFAULT 0);
                CREATE TABLE IF NOT EXISTS cache(
                    id INTEGER PRIMARY KEY, payload BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS progress(
                    name TEXT PRIMARY KEY, value INTEGER NOT NULL);
                CREATE TEMP TABLE selected(id INTEGER PRIMARY KEY);
            """)
            # An accepted checkpoint may have committed just before power loss.
            # Its history stays authoritative even if the cache is later removed.
            with self.db:
                for event in head.read()["history"]:
                    book = event["body"].get("book")
                    if book:
                        number = source.discovery_id(book["source_id"])
                        self.db.execute("INSERT OR IGNORE INTO selected VALUES(?)", (number,))
                        if not self.recover_first_attempt:
                            continue
                        restored = self.db.execute(
                            "UPDATE editions SET attempts=1 WHERE id=? AND attempts=0", (number,))
                        if restored.rowcount:
                            self._save("rounds", self._value("rounds") + 1)
            self.completed = self.old_rounds + self._value("rounds")
            known = "SELECT id FROM editions WHERE attempts>0"
            if self.recover_first_attempt:
                known += " UNION SELECT id FROM selected"
            self.discovered = self.db.execute(f"SELECT COUNT(*) FROM ({known})").fetchone()[0]
        except BaseException:
            self.close()
            raise

    def close(self):
        self.db.close()

    def _value(self, name):
        row = self.db.execute("SELECT value FROM progress WHERE name=?", (name,)).fetchone()
        return row[0] if row else 0

    def _save(self, name, value):
        self.db.execute("INSERT OR REPLACE INTO progress VALUES(?, ?)", (name, value))

    def _status(self, status, title, number=None):
        self.current = dict(status=status, title=title, key=f"pg-book-{number}" if number else "",
                            round=self.completed + 1, completed=self.completed,
                            discovered=self.discovered, warning=self.warning)
        return self.current

    def _request(self, cancel, function, *args):
        if cancel.wait(max(0, self.next_request - time.monotonic())):
            raise InterruptedError
        self.started = True
        try:
            return function(*args, cancel)
        finally:
            self.next_request = time.monotonic() + SPACING

    def _refresh(self, cancel):
        ids = candidates(self._request(cancel, source.download_book_index), cancel)
        old = {row[0] for row in self.db.execute("SELECT id FROM schedule")}
        # Start with an early catalog entry, then vary the order across machines.
        # A later refresh promotes newly listed books ahead of the backlog.
        first = min(ids)
        def priority(number):
            rank = int(en.digest([self.head.agent, number])[7:21], 16)
            return (-1 if not old and number == first else rank + ((1 << 56) if number in old else 0))
        pending = [(number, priority(number)) for number in ids]
        _check(cancel)
        with self.db:
            self.db.execute("DELETE FROM schedule")
            self.db.executemany("INSERT INTO schedule(id,priority) VALUES(?,?)", pending)
            self._save("updated", int(time.time()))
            _check(cancel)

    def _check_size(self, data):
        # Reject short poetry, fragments, etc. before creating a pending edition.
        for documents in (data.train_documents, data.validation_documents):
            length = 0
            for doc in documents:
                length += len(self.tokenizer.encode(doc, add_bos=True, add_eos=True))
                if length > self.context:
                    break
            else:
                raise ValueError("book partition too short for this checkpoint")

    def _payload(self, number, data):
        book = _book(data)
        if source.discovery_id(book["source_id"]) != number:
            raise ValueError("unexpected book identity")
        train = set(data.train_documents)
        if any(book["sha256"] == test.manifest.get("raw_sha256", test.manifest.get("input_sha256"))
               or book["dataset_id"] == test.manifest["dataset_id"]
               or not train.isdisjoint(test.validation_documents)
               for test in self.holdouts):
            raise ValueError("book overlaps evaluation")
        self._check_size(data)
        payload = canonical_json([data.manifest, data.train_documents, data.validation_documents])
        if len(payload) > MAX_PREPARED:
            raise ValueError("oversized prepared book")
        return book, payload

    def _cache(self, number, payload):
        self.db.execute("""DELETE FROM cache WHERE id IN (
            SELECT id FROM cache JOIN editions USING(id) ORDER BY last_read DESC LIMIT -1 OFFSET ?)""",
                        (CACHE_COUNT - 1,))
        self.db.execute("INSERT INTO cache VALUES(?,?)", (number, payload))

    def _remember(self, number, data):
        book, payload = self._payload(number, data)
        fingerprint = _fingerprint(book["title"])
        content = en.digest(sorted(data.train_documents + data.validation_documents))
        proof = en.sign(load_identity(self.head.identity), DOMAIN, book)
        with self.db:
            inserted = self.db.execute("""INSERT OR IGNORE INTO editions(id,title,digest,body,proof)
                                           VALUES(?,?,?,?,?)""",
                                       (number, fingerprint, book["sha256"], content, proof))
            if not inserted.rowcount:
                raise ValueError("duplicate edition")
            self._cache(number, payload)

    def _cached(self, pending):
        comparator = "=0" if pending else ">0"
        rows = self.db.execute(f"""SELECT id,payload FROM cache JOIN editions USING(id)
            WHERE attempts{comparator} AND length(payload)<=? ORDER BY last_read""", (MAX_PREPARED,))
        for number, payload in list(rows):
            try:
                manifest, train, validation = json.loads(payload)
                data = PreparedDataset(train, validation, manifest)
                if source.discovery_id(manifest["source_id"]) != number:
                    raise ValueError("wrong cached edition")
                # Reuse the optimizer's full split, signature and holdout checks
                # so a damaged entry cannot prevent use of other valid books.
                from .evolution import _checked_reader
                _checked_reader(data, self.holdouts, self.head.root, self.head.agent)
                self._check_size(data)
                self._status("cached", manifest["source"], number)
                return data
            except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
                with self.db:
                    self.db.execute("DELETE FROM cache WHERE id=?", (number,))
                    self.db.execute("DELETE FROM editions WHERE id=? AND attempts=0", (number,))

    def _fallback(self, cancel, report):
        _check(cancel)
        data = self._cached(False)
        if data is not None:
            return data, 0
        # A v0.1.1 user can still work offline before discovering a first book.
        # Never fetch these three as a substitute for an empty online catalog.
        if self.legacy.cache.is_dir():
            from . import catalog
            from .internet_learning import READERS, LIMIT, RATE
            for offset in range(len(READERS)):
                key = READERS[(self.completed + offset) % len(READERS)]
                target = self.legacy.cache / ("alice" if key == "pg-alice-11" else key)
                if target.is_dir() and not target.is_symlink():
                    try:
                        data = catalog.acquire_reader(self.legacy.cache, key, LIMIT, cancel, RATE)
                    except InterruptedError:
                        raise
                    except (ValueError, OSError, TypeError, KeyError, AttributeError):
                        continue
                    self._status("cached", data.manifest["source"])
                    self.current["key"] = key
                    return data, 0
        report(self._status("retrying", "Waiting for the book mirror"))
        return None, max(1, self.retry - time.monotonic())

    def _choices(self):
        return self.db.execute("""SELECT id FROM schedule WHERE skipped=0
            AND id NOT IN (SELECT id FROM editions) AND id NOT IN (SELECT id FROM selected)
            ORDER BY priority, id LIMIT ?""", (BATCH,)).fetchall()

    def _fetch(self, number, cancel):
        with tempfile.TemporaryDirectory(dir=self.head.root) as scratch:
            data = self._request(cancel, source.acquire_discovered, number, Path(scratch))
        _check(cancel)
        self._remember(number, data)
        return data

    def _defer(self, number, *, invalid):
        with self.db:
            if invalid:
                self.db.execute("UPDATE schedule SET skipped=1 WHERE id=?", (number,))
            else:
                self.db.execute("UPDATE schedule SET priority=(SELECT MAX(priority)+1 FROM schedule) WHERE id=?",
                                (number,))

    def acquire(self, cancel, report):
        _check(cancel)
        self.warning = ""
        now = time.monotonic()
        if now < self.retry:
            self.warning = "Mirror unavailable. Retrying discovery automatically."
            return self._fallback(cancel, report)
        age = time.time() - self._value("updated")
        if (age < 0 or age >= REFRESH) and now >= self.refresh_retry:
            report(self._status("discovering", "Checking the Project Gutenberg catalog"))
            try:
                self._refresh(cancel)
                self.delay = 10
            except InterruptedError:
                raise
            except (OSError, ValueError):
                self.refresh_retry = time.monotonic() + self.delay
                self.warning = "Catalog refresh failed. Retrying automatically."
                if not self._value("updated"):
                    self.retry = self.refresh_retry
                    self.delay = min(300, self.delay * 2)
                    return self._fallback(cancel, report)
                self.refresh_retry = time.monotonic() + 300
        pending = self._cached(True)
        if pending is not None:
            if not self.started:
                self.started = True
                if not source.check_book_online(source.discovery_id(self.current["key"])):
                    self.warning = "Mirror unavailable. Resuming the verified book."
                    self.current["warning"] = self.warning
                self.next_request = time.monotonic() + SPACING
            _check(cancel)
            return pending, 0
        choices = self._choices()
        for (number,) in choices:
            report(self._status("discovering", f"Checking book #{number}", number))
            try:
                data = self._fetch(number, cancel)
            except InterruptedError:
                raise
            except OSError:
                self.warning = "Mirror unavailable. Retrying discovery automatically."
                self.retry = time.monotonic() + self.delay
                self.delay = min(300, self.delay * 2)
                self._defer(number, invalid=False)
                return self._fallback(cancel, report)
            except ValueError:
                self._defer(number, invalid=True)
                self.warning = "Skipped an ineligible, duplicate or unverified book."
                continue
            self.delay = 10
            self.warning = ""
            self._status("downloaded", data.manifest["source"], number)
            return data, 0
        if len(choices) == BATCH:
            report(self._status("discovering", "Looking for another eligible book"))
            return None, 10
        if time.monotonic() < self.refresh_retry:
            self.retry = self.refresh_retry
            self.warning = "Catalog refresh failed. Retrying automatically."
            return self._fallback(cancel, report)
        self.warning = "No unseen eligible books remain. The catalog will refresh automatically."
        report(self._status("retrying", "Waiting for new books"))
        return None, min(300, max(1, REFRESH - (time.time() - self._value("updated"))))

    def complete(self):
        key = self.current["key"]
        with self.db:
            if key.startswith("pg-book-"):
                number = source.discovery_id(key)
                first = self.db.execute("SELECT attempts FROM editions WHERE id=?", (number,)).fetchone()[0] == 0
                self.db.execute("UPDATE editions SET attempts=attempts+1,last_read=? WHERE id=?",
                                (self.completed + 1, number))
                self.discovered += int(first)
            self._save("rounds", self._value("rounds") + 1)
        self.completed += 1
        self.current = dict(self.current, completed=self.completed, discovered=self.discovered)
