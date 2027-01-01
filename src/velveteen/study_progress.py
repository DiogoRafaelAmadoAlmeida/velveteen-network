"""One small local cursor per subject in the existing reader database."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from . import enrollment as en
from .book_progress import Cursor, adjust
from .study_material import EDITION, SUBJECTS, TITLES, unit
from .tokenizer import PAD_ID


@dataclass(frozen=True)
class Lesson:
    topic: str
    page: Cursor
    rate: float
    streak: int
    attempts: int
    accepted: int
    tokens: torch.Tensor

    def window(self, context):
        if self.page.total >= context:
            return self.page.window(self.tokens, context)
        # Very long contexts can exceed a small unit. Padding is never a label.
        ids = torch.full((1, context), PAD_ID, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        ids[0, :self.page.total] = self.tokens[:-1]
        labels[0, :self.page.total] = self.tokens[1:]
        return 0, ids, labels

    def report(self):
        return dict(subject=self.topic, title=TITLES[self.topic], unit=self.page.number + 1,
                    attempts=self.attempts, total_accepted=self.accepted, **self.page.report(self.rate))


class StudyProgress:
    def __init__(self, books, pipe, evaluation, ceiling, cancel, tokenize):
        self.books, self.db, self.pipe = books, books.db, pipe
        self.context, self.ceiling = pipe.config.context_length, ceiling
        self.cancel, self.tokenize = cancel, tokenize
        self.binding = en.digest([EDITION, pipe.owner, pipe.tokenizer.tokenizer_id, evaluation, self.context])
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS study_position(
                subject TEXT PRIMARY KEY, unit INTEGER NOT NULL, binding TEXT NOT NULL, position INTEGER NOT NULL,
                accepted_here INTEGER NOT NULL, rate REAL NOT NULL, streak INTEGER NOT NULL,
                attempts INTEGER NOT NULL, accepted INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS study_pending(
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), topic TEXT NOT NULL, parent TEXT NOT NULL,
                dataset TEXT NOT NULL, start INTEGER NOT NULL, rate REAL NOT NULL, rounds INTEGER NOT NULL);
        """)
        self.turn = self.db.execute("SELECT COALESCE(SUM(attempts),0) FROM study_position").fetchone()[0]
        self.last_book = books._value("study_last_book")
        pending = self.db.execute("SELECT topic,parent,dataset,start,rate,rounds FROM study_pending").fetchone()
        if pending:
            self._recover(*pending)

    @property
    def due(self):
        # A book already gets every other fresh window in mixed mode. Only
        # give it an extra window when literature alone needs attention.
        completed = self.books._value("rounds") - self.last_book
        if self.turn % 2 and self._recovery == ("literature",):
            return completed >= 2
        return not self.turn or completed != 0

    @property
    def _recovery(self):
        return getattr(getattr(self.pipe, "study_guard", None), "recovery_topics", ())

    def _bind(self, material):
        return en.digest([self.binding, material.data.manifest["dataset_id"]])

    def _first_unit(self, topic):
        # Give different readers distinct starting units without a coordinator.
        return int(en.digest([self.binding, topic])[7:15], 16) % unit(topic, 0).count

    def next(self):
        cycle, index = divmod(self.turn, len(SUBJECTS))
        priority = [t for t in self._recovery if t in SUBJECTS]
        # Alternate which half of the rotation can be redirected. Each
        # subject keeps a guaranteed ordinary turn every two cycles, even
        # if the network view changes or this reader restarts.
        topic = SUBJECTS[index]
        if priority and (cycle + index) % 2 == 0:
            topic = priority[(self.turn // 2) % len(priority)]
        return self._lesson(topic)

    def _lesson(self, topic):
        row = self.db.execute("""SELECT unit,binding,position,accepted_here,rate,streak,attempts,accepted
                                 FROM study_position WHERE subject=?""", (topic,)).fetchone()
        if row:
            number, binding, position, here, rate, streak, attempts, accepted = row
        else:
            number = self._first_unit(topic)
            # A mature reader can be using a much smaller rate than a seed.
            # Do not jump back to .001 on first contact with a new subject.
            book = self.db.execute("SELECT rate FROM book_rate").fetchone()
            recent = self.pipe.state.get("evidence", {}).get("lr", .001)
            rate = max(1e-5, min(.001, book[0] if book else .001, recent))
            binding, position, here, streak, attempts, accepted = None, 0, 0, 0, 0, 0
        material = unit(topic, number)
        data = material.data
        tokens = self.tokenize(self.pipe.tokenizer, data.train_documents, self.cancel)
        total = tokens.numel() - 1
        if (row and binding != self._bind(material) or not 0 <= position < total
                or position % self.context or not 0 <= here <= position // self.context <= attempts
                or not here <= accepted <= attempts or not 0 < rate <= 1 or not math.isfinite(rate)
                or streak not in (-2, -1, 0, 1)):
            raise ValueError("invalid study cursor or changed lesson material")
        page = Cursor(number, self._bind(material), position, total, position // self.context, here)
        return Lesson(topic, page, min(rate, self.ceiling), streak, attempts, accepted, tokens), data

    def _recover(self, topic, parent, dataset, start, rate, rounds):
        # Reconstruct the intended lesson, independent of today's peer hints.
        if topic not in SUBJECTS:
            raise ValueError("invalid pending study subject")
        lesson, data = self._lesson(topic)
        if dataset != data.manifest["dataset_id"] or start != lesson.window(self.context)[0]:
            raise ValueError("unresolved study attempt differs from the saved lesson")
        tip = self.pipe.tip
        while tip and tip != parent:
            if self.cancel.is_set():
                raise InterruptedError("study recovery stopped")
            record = self.pipe._event(tip)
            tip = record["previous"]
            if tip == parent:
                evidence = record["evidence"]
                proof = evidence.get("provenance", {})
                if (record["action"] == "train" and record.get("author", self.pipe.owner) == self.pipe.owner
                        and proof.get("dataset") == dataset and proof.get("start") == start
                        and evidence.get("lr") == rate):
                    self.finish(lesson, True, rounds=rounds, rate=rate)
                    return
        with self.db:
            self.db.execute("DELETE FROM study_pending")

    def begin(self, lesson, dataset, start):
        with self.db:
            self.db.execute("INSERT INTO study_pending VALUES(1,?,?,?,?,?,?)",
                            (lesson.topic, self.pipe.tip, dataset, start, lesson.rate, self.books._value("rounds")))

    def finish(self, lesson, accepted, *, rounds=None, rate=None):
        page, topic = lesson.page, lesson.topic
        rate, streak = adjust(lesson.rate if rate is None else rate, lesson.streak, accepted, self.ceiling)
        position = min(page.position + self.context, page.total)
        attempted, saved = lesson.attempts + 1, lesson.accepted + int(accepted)
        report = dict(lesson.report(), position=position, attempted=page.attempted + 1,
                      accepted=page.accepted + int(accepted), attempts=attempted,
                      total_accepted=saved, lr=rate, last_accepted=accepted)
        number, here = page.number, report["accepted"]
        if position == page.total:
            number, position, here = (number + 1) % unit(topic, number).count, 0, 0
        binding = self._bind(unit(topic, number))
        rounds = self.books._value("rounds") if rounds is None else rounds
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO study_position VALUES(?,?,?,?,?,?,?,?,?)",
                            (topic, number, binding, position, here, rate, streak, attempted, saved))
            self.books._save("study_last_book", rounds)
            self.db.execute("DELETE FROM study_pending")
        self.turn += 1
        self.last_book = rounds
        return report
