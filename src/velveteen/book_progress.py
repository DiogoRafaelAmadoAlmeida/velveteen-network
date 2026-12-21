"""Local traversal of verified editions. Only the model journal selects weights."""
from __future__ import annotations

from dataclasses import dataclass
import math

from . import enrollment as en
from .language_data import discovery_id


def binding_for(manifest, owner, tokenizer_id, evaluation, context):
    """Unchanged splits remain valid if the mirror refreshes only its RDF metadata."""
    return en.digest(["book-pass-v1", owner, tokenizer_id, evaluation, context,
                      manifest["source_id"], manifest["raw_sha256"],
                      manifest["train_sha256"], manifest["validation_sha256"]])


def adjust(rate, streak, accepted, ceiling):
    """React to runs of results, ignoring isolated reversals. Never relax the exam."""
    streak = max(0, streak) + 1 if accepted else min(0, streak) - 1
    if streak == -3:
        return max(min(1e-5, ceiling), rate / 2), 0
    if streak == 2:
        return min(ceiling, rate * 1.25), 0
    return rate, streak


@dataclass(frozen=True)
class Cursor:
    number: int
    binding: str
    position: int
    total: int
    attempted: int
    accepted: int

    def report(self, rate):
        return dict(position=self.position, total=self.total, attempted=self.attempted,
                    accepted=self.accepted, lr=rate)

    def window(self, tokens, context):
        # A signed v1 step always has a full context of inputs. At the end,
        # use earlier words as context but never train on the same label twice.
        start = min(self.position, self.total - context)
        inputs = tokens[start:start + context].unsqueeze(0)
        labels = tokens[start + 1:start + context + 1].unsqueeze(0)
        if start < self.position:
            labels = labels.clone()
            labels[:, :self.position - start] = -100  # cross_entropy ignore_index
        return start, inputs, labels


class ReadingProgress:
    """One reader owns the training lock. Keep coverage and rate in one transaction.

    The signed model selection lives on disk, outside SQLite. Record the intended
    parent before computing so a crash after selection can be reconciled exactly
    once. An interrupted or unverified attempt never advances the cursor.
    """

    def __init__(self, books, pipeline, evaluation, ceiling, cancel):
        self.books, self.db = books, books.db
        self.context, self.ceiling = pipeline.config.context_length, ceiling
        self.domain = (pipeline.owner, pipeline.tokenizer.tokenizer_id, evaluation, self.context)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS book_rate(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), rate REAL NOT NULL, streak INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS book_pending(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), id INTEGER NOT NULL, position INTEGER NOT NULL,
                parent TEXT NOT NULL, dataset TEXT NOT NULL, start INTEGER NOT NULL, rate REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS book_review(
                id INTEGER PRIMARY KEY, revision TEXT NOT NULL, targets INTEGER NOT NULL, loss REAL NOT NULL);
        """)
        row = self.db.execute("SELECT rate,streak FROM book_rate").fetchone()
        rate, self.streak = row or (.001, 0)
        if not 0 < rate <= 1 or self.streak not in (-2, -1, 0, 1):
            raise ValueError("invalid reader learning rate state")
        self.rate = min(ceiling, max(min(ceiling, 1e-5), rate))
        pending = self.db.execute("SELECT id,position,parent,dataset,start,rate FROM book_pending").fetchone()
        if pending:
            number, position, parent, dataset, start, used = pending
            if self._selected(pipeline, cancel, parent, number, dataset, start, used):
                page = self._get(number)
                if page is None or page.position != position or start != min(position, page.total - self.context):
                    raise ValueError("reader progress differs from the signed step")
                self.finish(page, True)
            else:
                # No selected successor. Retry this material on its next visit.
                with self.db:
                    self.db.execute("DELETE FROM book_pending")

    @staticmethod
    def _selected(pipeline, cancel, parent, number, dataset, start, rate):
        # Usually zero or one lookup. A newer verified branch may also
        # contain the step. Only the exact successor can acknowledge it.
        tip = pipeline.tip
        while tip and tip != parent:
            if cancel.is_set():
                raise InterruptedError("book recovery stopped")
            record = pipeline._event(tip)
            tip = record["previous"]
            if tip == parent:
                evidence = record["evidence"]
                proof = evidence.get("provenance", {})
                return (record["action"] == "train" and record.get("author", pipeline.owner) == pipeline.owner
                        and proof.get("dataset") == dataset and proof.get("start") == start
                        and proof.get("reader") == f"pg-book-{number}" and evidence.get("lr") == rate)
        return False

    def _get(self, number):
        row = self.db.execute("""SELECT id,dataset,position,total,attempted,accepted
                                 FROM book_coverage WHERE id=?""", (number,)).fetchone()
        if row is None:
            return None
        page = Cursor(*row)
        if (not 0 <= page.position < page.total or page.total < self.context
                or page.position != page.attempted * self.context
                or not 0 <= page.accepted <= page.attempted):
            raise ValueError("invalid book cursor")
        return page

    def open(self, manifest, total):
        number = discovery_id(manifest["source_id"])
        binding = binding_for(manifest, *self.domain)
        if total < self.context:
            raise ValueError("book has fewer targets than a context")
        page = self._get(number)
        if page is None:
            with self.db:
                self.db.execute("INSERT INTO book_coverage(id,dataset,position,total,attempted,accepted) "
                                "VALUES(?,?,0,?,0,0)", (number, binding, total))
            return Cursor(number, binding, 0, total, 0, 0)
        if page.binding != binding or page.total != total:
            raise ValueError("book or tokenizer changed during a reading pass")
        return page

    def begin(self, page, parent, dataset, start, review=None):
        with self.db:
            if review is not None:
                targets, loss = review
                if not math.isfinite(loss) or loss < 0:
                    raise ValueError("invalid book validation score")
                self.db.execute("INSERT OR REPLACE INTO book_review VALUES(?,?,?,?)",
                                (page.number, parent, targets, loss))
            self.db.execute("INSERT INTO book_pending VALUES(1,?,?,?,?,?,?)",
                            (page.number, page.position, parent, dataset, start, self.rate))

    def finish(self, page, accepted):
        next_page = Cursor(page.number, page.binding, min(page.total, page.position + self.context),
                           page.total, page.attempted + 1, page.accepted + int(accepted))
        rate, streak = adjust(self.rate, self.streak, accepted, self.ceiling)
        books = self.books
        with self.db:
            old = self.db.execute("SELECT attempts FROM editions WHERE id=?", (page.number,)).fetchone()
            if old is None:
                raise ValueError("missing edition for completed window")
            changed = self.db.execute("""UPDATE book_coverage SET position=?,attempted=?,accepted=?
                         WHERE id=? AND dataset=? AND position=?""",
                         (next_page.position, next_page.attempted, next_page.accepted,
                          page.number, page.binding, page.position))
            if changed.rowcount != 1:
                raise ValueError("stale book cursor")
            self.db.execute("UPDATE editions SET attempts=attempts+1,last_read=? WHERE id=?",
                            (books.completed + 1, page.number))
            books._save("rounds", books._value("rounds") + 1)
            self.db.execute("INSERT OR REPLACE INTO book_rate VALUES(1,?,?)", (rate, streak))
            self.db.execute("DELETE FROM book_pending")
        books.completed += 1
        books.discovered += int(old[0] == 0)
        self.rate, self.streak = rate, streak
        return next_page
