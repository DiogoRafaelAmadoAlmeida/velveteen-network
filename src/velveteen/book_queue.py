"""Resumable public-book selection for the shared decoder only."""
from __future__ import annotations

from itertools import zip_longest
import json

from . import book_discovery as books, enrollment as en
from .book_progress import binding_for
from .dataset import PreparedDataset, canonical_json
from .evolution import _checked_reader
from .identity import agent_id_from_public_key, load_identity


class BookQueue(books.BookDiscovery):
    """Treat every old sampled edition as unread until a full pass is recorded.

    Mirror access remains in BookDiscovery.acquire. This queue runs under the
    same reader lock and makes no participation or checkpoint decisions.
    """

    recover_first_attempt = False

    def __init__(self, head):
        super().__init__(head)
        try:
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS book_coverage(
                    id INTEGER PRIMARY KEY, dataset TEXT NOT NULL, position INTEGER NOT NULL,
                    total INTEGER NOT NULL, attempted INTEGER NOT NULL, accepted INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS book_deferred(id INTEGER PRIMARY KEY, retry_at INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS book_originals(id INTEGER PRIMARY KEY, book BLOB);
                CREATE TABLE IF NOT EXISTS book_rechecks(
                    id INTEGER NOT NULL, dataset TEXT NOT NULL, book BLOB NOT NULL,
                    proof TEXT NOT NULL, PRIMARY KEY(id,dataset));
            """)
            self._retain_receipts()
        except BaseException:
            self.close()
            raise

    def _retain_receipts(self):
        # Older stores kept just a signature after eviction. Retain the small
        # signed bodies that we can recover, before evicting any more books.
        # These are verification inputs, never a substitute for a signature.
        missing = {row[0] for row in self.db.execute("""SELECT id FROM editions
            WHERE id NOT IN (SELECT id FROM book_originals)
              AND id NOT IN (SELECT id FROM book_rechecks)""")}
        if not missing:
            return
        with self.db:
            for event in self.head.read()["history"]:
                book = event["body"].get("book")
                if book and event.get("author") == self.head.agent:
                    number = books.source.discovery_id(book["source_id"])
                    if number in missing:
                        self.db.execute("INSERT INTO book_originals VALUES(?,?)", (number, canonical_json(book)))
                        missing.remove(number)
            for number, payload in self.db.execute("""SELECT id,
                    CASE WHEN length(payload)<=? THEN payload END FROM cache
                    """, (books.MAX_PREPARED,)).fetchall():
                if number not in missing:
                    continue
                try:
                    manifest, train, validation = json.loads(payload)
                    body = canonical_json(books._book(PreparedDataset(train, validation, manifest)))
                except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
                    body = None  # Corrupt cache is distinct from an unrecoverable legacy eviction.
                self.db.execute("INSERT INTO book_originals VALUES(?,?)", (number, body))

    def _backlog(self, *, cached=False):
        # A local receipt survives both cache eviction and catalog churn.
        # An interrupted pass takes precedence over alternating old/new books.
        return self.db.execute("""
            SELECT e.id, (c.id IS NOT NULL OR e.attempts=0 OR e.id=?) AS resume
            FROM editions e LEFT JOIN book_coverage c USING(id)
            LEFT JOIN book_deferred d USING(id) LEFT JOIN cache b USING(id)
            WHERE (c.id IS NULL OR c.position<c.total) AND (d.retry_at IS NULL OR d.retry_at<=?)
                AND (?=0 OR b.id IS NOT NULL)
            ORDER BY resume DESC, b.id IS NULL, d.id IS NOT NULL, e.last_read, e.id LIMIT ?
        """, (self._value("book_active"), int(books.time.time()), int(cached), books.BATCH)).fetchall()

    def _choices(self):
        old = self._backlog()
        # A peer's selection can help choose new material first. It cannot
        # complete this reader's own pass or permanently exclude a book.
        fresh = self.db.execute("""
            SELECT id FROM schedule WHERE skipped=0 AND id NOT IN (SELECT id FROM editions)
            ORDER BY id IN (SELECT id FROM selected), priority, id LIMIT ?
        """, (books.BATCH,)).fetchall()
        queues = ([(number,) for number, _ in old], fresh)
        if self._value("book_prefer_new") and not (old and old[0][1]):
            queues = queues[::-1]
        return [row for pair in zip_longest(*queues) for row in pair if row][:books.BATCH]

    def _selected(self, number):
        with self.db:
            self.db.execute("DELETE FROM book_deferred WHERE id=?", (number,))
            if self._value("book_active") != number:
                attempts, = self.db.execute("SELECT attempts FROM editions WHERE id=?", (number,)).fetchone()
                self._save("book_prefer_new", int(attempts > 0))
                self._save("book_active", number)

    def _defer(self, number, *, invalid):
        if not self.db.execute("SELECT 1 FROM editions WHERE id=?", (number,)).fetchone():
            return super()._defer(number, invalid=invalid)
        # A changed or unavailable copy must not replace the original receipt,
        # advance the cursor, or monopolize the front of the queue.
        delay = books.REFRESH if invalid else 300
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO book_deferred VALUES(?,?)",
                            (number, int(books.time.time()) + delay))
            self._save("book_prefer_new", 1)

    def _check_binding(self, number, data):
        row = self.db.execute("SELECT dataset FROM book_coverage WHERE id=?", (number,)).fetchone()
        if row and row[0] != binding_for(data.manifest, self.head.agent, self.tokenizer.tokenizer_id,
                                         self.holdouts[0].manifest["dataset_id"], self.context):
            raise ValueError("the book splits changed during a reading pass")

    def _from_cache(self, number):
        row = self.db.execute("SELECT payload FROM cache WHERE id=? AND length(payload)<=?",
                              (number, books.MAX_PREPARED)).fetchone()
        if row is None:
            return None
        try:
            manifest, train, validation = json.loads(row[0])
            data = PreparedDataset(train, validation, manifest)
            if books.source.discovery_id(manifest["source_id"]) != number:
                raise ValueError("wrong cached edition")
            _checked_reader(data, self.holdouts, self.head.root, self.head.agent)
            self._check_size(data)
            self._check_binding(number, data)
            return data
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
            # Leave every signed receipt intact. A replacement payload can
            # only come from the approved mirror after fresh verification.
            return None

    def _cached(self, pending):
        choices = self._choices()[:1] if pending else self._backlog(cached=True)
        for number, *_ in choices:
            data = self._from_cache(number)
            if data is not None:
                self._selected(number)
                self._status("cached", data.manifest["source"], number)
                return data
        return None

    def _fallback(self, cancel, report):
        books._check(cancel)
        data = self._cached(False)
        if data is not None:
            return data, 0
        report(self._status("retrying", "Waiting for the book mirror"))
        return None, max(1, self.retry - books.time.monotonic())

    def _fetch(self, number, cancel):
        books._check(cancel)
        data = self._from_cache(number)
        if data is None:
            data = super()._fetch(number, cancel)
        self._selected(number)
        return data

    def _check_original(self, number, original, candidate):
        if not isinstance(original, str) or len(original) != 192 or original != original.lower():
            raise ValueError("invalid original acquisition encoding")
        proof = bytes.fromhex(original)
        if len(proof) != 96 or agent_id_from_public_key(proof[:32]) != self.head.agent:
            raise ValueError("invalid original acquisition identity")
        saved = self.db.execute("SELECT book FROM book_originals WHERE id=?", (number,)).fetchone()
        if saved:
            if not saved[0]:
                raise ValueError("unverifiable cached receipt")
            book = json.loads(saved[0])
            signer = en.signer(original, books.DOMAIN, book)
        else:
            previous = self.db.execute("SELECT book,proof FROM book_rechecks WHERE id=? LIMIT 1",
                                       (number,)).fetchone()
            if not previous:
                # The old one-window reader evicted some editions without even
                # retaining their dataset IDs. Only fresh independent admission
                # of the same raw text is possible, never offline re-signing.
                return
            book = json.loads(previous[0])
            signer = en.signer(previous[1], books.RECHECK_DOMAIN, dict(original=original, book=book))
        if (signer != self.head.agent or book["source_id"] != f"pg-book-{number}"
                or book["sha256"] != candidate["sha256"] or book["bytes"] != candidate["bytes"]
                or books._fingerprint(book["title"]) != books._fingerprint(candidate["title"])):
            raise ValueError("the original book signature changed")

    def _remember(self, number, data):
        row = self.db.execute("SELECT title,digest,body,proof FROM editions WHERE id=?", (number,)).fetchone()
        if row is None:
            super()._remember(number, data)
            with self.db:
                self.db.execute("INSERT INTO book_originals VALUES(?,?)",
                                (number, canonical_json(books._book(data))))
            _checked_reader(data, self.holdouts, self.head.root, self.head.agent)
            return
        # Only the normal, freshly validated RDF + text download reaches this
        # hook. A cached payload can never authorize a new signature.
        book, payload = self._payload(number, data)
        title, raw, body, original = row
        if (title != books._fingerprint(book["title"]) or raw != book["sha256"]
                or body != en.digest(sorted(data.train_documents + data.validation_documents))):
            raise ValueError("the mirror no longer serves the recorded edition")
        self._check_binding(number, data)
        try:
            books.admission(self.head.root, data, self.head.agent)
        except ValueError:
            # The signed dataset ID includes a digest of volatile RDF metadata.
            # Issue a separate proof for the freshly approved *same* raw text.
            self._check_original(number, original, book)
            receipt = en.sign(load_identity(self.head.identity), books.RECHECK_DOMAIN,
                              dict(original=original, book=book))
            with self.db:
                self.db.execute("INSERT OR IGNORE INTO book_rechecks VALUES(?,?,?,?)",
                                (number, book["dataset_id"], canonical_json(book), receipt))
        _checked_reader(data, self.holdouts, self.head.root, self.head.agent)
        with self.db:
            # A fresh copy may also recover the exact original signed body
            # of an evicted legacy book before it leaves the cache again.
            self.db.execute("""INSERT OR IGNORE INTO book_originals
                SELECT ?,? WHERE NOT EXISTS (SELECT 1 FROM book_rechecks WHERE id=? AND dataset=?)""",
                            (number, canonical_json(book), number, book["dataset_id"]))
            self.db.execute("DELETE FROM cache WHERE id=?", (number,))
            self._cache(number, payload)
