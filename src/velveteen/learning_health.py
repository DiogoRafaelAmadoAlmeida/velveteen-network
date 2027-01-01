"""Bounded desktop measurements. A plateau schedules a comparison, never a promotion."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

from . import enrollment as en
from .adaptive_reading import ReadingPlan
from .checkpoint_sync import _durable_json
from .reader_totals import ReaderTotals
from .study_guard import TOLERANCE
from .study_material import TITLES


DOMAIN = "velveteen-local-learning-health-v1"
WINDOW = 1000
MIN_GAIN = .0005
PATIENCE = 3
HISTORY = 8
POINTS = 31
ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError, OverflowError, AttributeError)


@dataclass(frozen=True)
class Period:
    attempts: int = 0
    accepted: int = 0
    gain: float = 0.
    seconds: float = 0.

    def add(self, result, seconds):
        # A rejected proposal spends time but contributes no improvement.
        accepted = result["accepted"]
        gain = result["before"] - result["after"] if accepted else 0.
        return Period(self.attempts + 1, self.accepted + int(accepted),
                      self.gain + gain, self.seconds + seconds)

    def report(self):
        return dict(**asdict(self),
                    per_hour=self.gain * 3600 / self.seconds if self.seconds else None,
                    per_thousand=self.gain * WINDOW / self.attempts if self.attempts else None)


def assessment(completed, active):
    """A low-gain signal justifies a controlled comparison, never automatic growth."""
    slow = 0
    for period in reversed(completed):
        if period.gain >= MIN_GAIN or slow == PATIENCE:
            break
        slow += 1
    if slow and active.gain >= MIN_GAIN:
        status = "recovering"
    elif slow == PATIENCE:
        status = "possible_plateau"
    elif slow:
        status = "slow"
    elif completed:
        status = "improving"
    else:
        status = "collecting"
    return dict(status=status, consecutive=slow, threshold=MIN_GAIN, required=PATIENCE, window=WINDOW)


def _recent(pipe):
    # The selected tip has already passed journal replay. Read a short suffix
    # once on startup or adoption. A generation is not a unit of elapsed time.
    body = pipe.state
    series = []
    while body["generation"]:
        # A growth record preserves predictions and does not advance generation.
        if body["action"] == "train":
            series.append(body["loss"])
            if len(series) == POINTS:
                break
            if body["generation"] == 1:
                series.append(body["evidence"]["before"])
                break
        body = pipe.journal.read(body["previous"])
    return series[::-1]


def _continues(pipe, tip):
    """Only a verified train-only suffix can keep a local timing comparison."""
    body = pipe.state
    if body["action"] != "train":
        return False
    if body["previous"] == tip:
        return True
    generation = pipe.journal.read(tip)["generation"]
    while body["action"] == "train" and body["generation"] > generation + 1:
        body = pipe.journal.read(body["previous"])
    return body["action"] == "train" and body["previous"] == tip


def _safe(path: Path):
    return not (path.parent.is_symlink() or path.is_symlink() or path.exists() and
                (not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size > 16384))


class LearningHealth:
    """Single writer under the pipeline lock. Pollers only read published snapshots."""

    def __init__(self, pipe):
        self.path = pipe.root / "learning-health.json"
        self.totals = ReaderTotals(pipe)
        self.unsaved = False
        self.snapshot = None
        self._reset(pipe)
        try:
            if _safe(self.path) and self.path.exists():
                saved = json.loads(self.path.read_bytes())
                body = saved["body"]
                if (en.signer(saved["signature"], DOMAIN, body) != pipe.owner
                        or body["genesis"] != pipe.space
                        or body["tip"] != pipe.tip and not _continues(pipe, body["tip"])):
                    return
                periods = [Period(**row) for row in body["completed"]]
                self.active = Period(**body["active"])
                self.completed = periods[-HISTORY:]
                self.reading = ReadingPlan(body.get("reading"))
                self.trial = body.get("trial")
                if self.trial and self.trial["status"] == "testing":
                    self.trial = dict(self.trial, status="interrupted", remaining=0)
                guard = pipe.study_guard
                if guard and body["tip"] == pipe.tip and body["limits"] == guard.limits:
                    self.scores = body["scores"]
        except ERRORS:
            # Missing or damaged telemetry cannot invalidate a training workspace.
            self._reset(pipe)

    def _reset(self, pipe):
        self.tip = pipe.tip
        self.reading = ReadingPlan()
        self.trial = None
        self.completed, self.active, self.scores = [], Period(), None
        try:
            self.series = _recent(pipe)
        except ERRORS:
            self.series = []

    def _retention(self, pipe):
        guard = pipe.study_guard
        if not guard:
            return None
        scores = guard.selected_scores(pipe.state)
        if scores is not None:
            self.scores = scores
        elif self.scores is None and pipe.ready:
            # Growth and interrupted upgrades can leave the prior measurements
            # bound to an older digest list. Never display them for new weights.
            try:
                if all(pipe.worker._path(pipe.space, h).is_file() for h in pipe.state["digests"]):
                    self.scores = guard.measure(pipe, pipe.state)
            except ERRORS:
                pass  # Leave retention pending until the next successful check.
        checks = []
        if self.scores:
            for topic in guard.items:
                limit = guard.limits[topic]
                loss = self.scores[topic]
                checks.append(dict(subject=TITLES.get(topic, "Literature"), baseline=limit,
                                   loss=loss, passed=loss <= limit + TOLERANCE))
        return checks

    def _publish(self, pipe, retention):
        self.snapshot = dict(revision=self.tip, generation=pipe.state["generation"],
                             loss=pipe.state["loss"], series=self.series, retention=retention,
                             active=self.active.report(), completed=[p.report() for p in self.completed],
                             plateau=assessment(self.completed, self.active), unsaved=self.unsaved,
                             trial=self.trial, reading=self.reading.report())

    def due(self, pipe):
        return (pipe.tip == self.tip and not self.unsaved and
                (not self.trial or not self.trial["remaining"] and self.trial["status"] != "testing")
                and len(self.completed) >= PATIENCE
                and all(p.attempts == WINDOW for p in self.completed[-PATIENCE:])
                and assessment(self.completed, self.active)["status"] == "possible_plateau")

    def trial_result(self, pipe, status, remaining, **details):
        if self.tip != pipe.tip:
            self._reset(pipe)
        self.trial = dict(status=status, remaining=remaining, **details)
        self._save(pipe)

    def select(self, pipe):
        """A peer can extend our branch without completing an attempt on this reader."""
        if self.snapshot and self.tip == pipe.tip:
            return
        if self.tip != pipe.tip:
            try:
                if _continues(pipe, self.tip):
                    self.series = _recent(pipe)
                    self.tip, self.scores = pipe.tip, None
                else:
                    self._reset(pipe)
            except ERRORS:
                self._reset(pipe)
            self._save(pipe)
            return
        self._publish(pipe, self._retention(pipe))

    def record(self, pipe, parent, seconds, *, reading=None):
        """Observe only a fully completed step, after the reading cursor commits."""
        if not math.isfinite(seconds) or seconds <= 0:
            return
        if self.tip != parent:
            self._reset(pipe)
            self.series = []
        if reading:
            self.reading.record(**reading, result=pipe.last, seconds=seconds)
        if pipe.last["accepted"]:
            self.scores = None
            self.series = ((self.series or [pipe.last["before"]]) + [pipe.state["loss"]])[-POINTS:]
        self.tip = pipe.tip
        self.totals.record(pipe, pipe.last, seconds)
        self.active = self.active.add(pipe.last, seconds)
        if self.active.attempts == WINDOW:
            self.completed = (self.completed + [self.active])[-HISTORY:]
            self.active = Period()
        if self.trial and self.trial["remaining"] > 0:
            self.trial = dict(self.trial, remaining=self.trial["remaining"] - 1)
        self._save(pipe)

    def _save(self, pipe):
        retention = self._retention(pipe)
        try:
            if not _safe(self.path) or not _safe(self.path.with_suffix(".tmp")):
                raise ValueError("unsafe statistics path")
            body = dict(genesis=pipe.space, tip=self.tip, active=asdict(self.active),
                        completed=[asdict(p) for p in self.completed], scores=self.scores, trial=self.trial,
                        reading=self.reading.state,
                        limits=pipe.study_guard.limits if pipe.study_guard else None)
            _durable_json(self.path, dict(body=body, signature=en.sign(pipe.key, DOMAIN, body)))
            self.unsaved = False
        except ERRORS:
            self.unsaved = True
        self._publish(pipe, retention)
