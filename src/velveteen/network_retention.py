"""Locally measured retention objectives from authenticated Holochain status."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from itertools import islice
import json
import math
import os
import stat
from threading import Lock
from types import SimpleNamespace
import time

from . import enrollment as en
from .checkpoint_sync import _durable_json, _sync_directory
from .generations import _id
from .model_parallel import FAULT
from .parallel_layers import Stage, weight_bytes
from .parallel_worker import MIB, checked_config, content
from .study_guard import StudyGuard
from .study_material import TITLES, probes

MAX_REFERENCES = 32
GRACE_SECONDS = 600
RETRY_SECONDS = 60
SCORE_DOMAIN = "velveteen-independent-study-scores-v1"


def _names(topics):
    return [TITLES.get(k, "Literature") for k in topics]


class _MissingLayer(ValueError):
    pass


def _measure(pipe, body, layers=None):
    """Use only the exact stages of a proven ancestor, even before layer growth."""
    config = checked_config(body["config"])

    def read(index, digest, hosts):
        if body["digests"][index] != digest:
            raise ValueError("unrelated reference layer")
        if layers and digest in layers:
            return layers[digest]
        if not pipe.worker.present(pipe.space, digest):
            raise _MissingLayer(index)
        return pipe.worker.read(pipe.space, digest)

    state = dict(body, placements=[[] for _ in body["digests"]])
    ref = SimpleNamespace(config=config, tokenizer=pipe.tokenizer, state=state, _read=read,
                          _local=lambda s: Stage(config, 0, read(0, s["digests"][0], [])))
    return StudyGuard.for_measurement(ref).measure(ref, state)


class StudyRecords:
    """Local measurements only. No wire import or export. One entry per signed revision."""

    def __init__(self, pipe):
        self.path = pipe.root / "study-scores"
        self.binding = en.digest([SCORE_DOMAIN, pipe.space, pipe.journal.evaluation,
                                  pipe.tokenizer.tokenizer_id, probes()])

    def _file(self, tip):
        if (not _id(tip) or self.path.parent.is_symlink() or self.path.is_symlink()):
            raise ValueError("unsafe study score path")
        return self.path / (tip[7:] + ".json")

    def read(self, pipe, tip):
        path = self._file(tip)
        if not os.path.lexists(path):
            return None
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 4096:
            raise ValueError("unsafe study score record")
        saved = json.loads(path.read_bytes())
        body = saved["body"]
        scores = body["scores"]
        if (body != dict(binding=self.binding, tip=tip, scores=scores)
                or en.signer(saved["signature"], SCORE_DOMAIN, body) != pipe.owner
                or not isinstance(scores, dict) or scores.keys() != probes().keys()
                or not all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in scores.values())):
            raise ValueError("invalid study score record")
        return scores

    def save(self, pipe, tip, scores):
        path = self._file(tip)
        if not self.path.exists():
            self.path.mkdir(mode=0o700)
            _sync_directory(self.path.parent)
        if not os.path.lexists(path):
            temp = path.with_suffix(".tmp")
            if os.path.lexists(temp):
                info = temp.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("unsafe temporary score record")
            # The tip commits to the complete ordered layer digests and config.
            body = dict(binding=self.binding, tip=tip, scores=scores)
            _durable_json(path, dict(body=body, signature=en.sign(pipe.key, SCORE_DOMAIN, body)))
        if self.read(pipe, tip) != scores:
            raise ValueError("could not confirm exact study scores")

    def preserve(self, pipe, tip, body):
        if self.read(pipe, tip) is None:
            self.save(pipe, tip, _measure(pipe, body))


@dataclass
class _Measurement:
    scores: dict | None = None
    retry: float = 0.
    missing: int | None = None
    attempts: int = 0


@dataclass
class _Reference:
    tip: str
    cursor: str | None
    generation: int
    head: str
    selected: int
    expires: float = 0.
    refusal: tuple[str, int, tuple[str, ...], float] | None = None
    checking: tuple[str, str | None] | None = None
    fallback: tuple[str, int] | None = None


class NetworkRetention:
    """Bound proof work, independent scoring and optional historical transfers.

    Proofs and scoring run under the model lock. The heartbeat can fetch one
    immutable layer outside it. A transfer cannot install or select a model.
    """

    def __init__(self):
        self.recent = ()
        self.references = OrderedDict()
        self.measurements = OrderedDict()
        self.details = {}
        self.status = self.declined = None
        self.request = self.received = None
        self.fetching = Lock()
        self.layers = OrderedDict()

    def detail(self, agent, row):
        info = self.details.get(agent)
        return info[2] if info and info[:2] == (row["tip"], row.get("study_anchor")) else {}

    def observe(self, tip):
        if not self.recent or self.recent[-1] != tip:
            self.recent = (*self.recent[-127:], tip)

    def remember(self, row, previous):
        """Keep candidate-specific evidence separate from current progress."""
        row = dict(row)
        row.pop("_retention", None)
        row.pop("_report", None)
        if previous and "_retention" in previous:
            row["_retention"] = previous["_retention"]
        if (row.get("catchup_status") == "declined" and row.get("history_tip") in self.recent
                and row["tip"] != row.get("history_tip")):
            row["_retention"] = row["tip"]
        if _id(row.get("study_anchor")):
            if (previous and previous["tip"] == row["tip"]
                    and previous.get("study_anchor") == row["study_anchor"] and "_report" in previous):
                row["_report"] = previous["_report"]
            report = row.get("study_refusal")
            if row.get("catchup_status") == "declined" and row.get("study_failed"):
                report = [row.get("history_tip"), row["study_failed"]]
            if (isinstance(report, list) and len(report) == 2 and _id(report[0])
                    and isinstance(report[1], list) and 0 < len(report[1]) <= len(TITLES) + 1
                    and all(type(k) is str and (k in TITLES or k == "literature") for k in report[1])):
                row["_report"] = report
        return row

    def refusal(self, pipe, tip, body):
        topics = pipe.study_guard.declined[pipe.tip, tip]
        if not self.declined or self.declined[:2] != (pipe.tip, tip):
            self.declined = (pipe.tip, tip, topics, time.monotonic() + GRACE_SECONDS)
        self.status = dict(state="declined", peers=1, estimated=False, subjects=_names(topics),
                           revision=body["generation"], reason="subjects" if topics else "exam")

    def advertise(self, pipe, row):
        guard = pipe.study_guard
        if guard and guard.baseline_tip:
            row["study_anchor"] = guard.baseline_tip
            decision = self.declined
            if decision and decision[0] == row["tip"]:
                if decision[1] == row.get("history_tip") and row.get("catchup_status") == "declined":
                    row["study_failed"] = list(decision[2])
                elif decision[2] and decision[3] > time.monotonic():
                    # The history high-water mark can move during the exam.
                    # Never label that newer candidate as having failed.
                    row["study_refusal"] = [decision[1], list(decision[2])]

    def _reference(self, pipe, agent, tip, anchor, selected):
        table = self.references
        key = agent, anchor
        item = table.get(key)
        # Both selected endpoints have been proved on this chain by the
        # pool. Keep an unfinished walk even if the peer advances every tick.
        continued = (item and item.head in (pipe.tip, pipe.state["previous"])
                     and (selected > item.selected or tip == pipe.tip))
        if item and (item.tip == tip or continued and item.cursor is not None):
            table.move_to_end(key)
            if item.tip != tip or item.head not in (pipe.tip, pipe.state["previous"]):
                item.refusal = item.checking = None
            item.tip, item.head, item.selected = tip, pipe.tip, selected
        else:
            body = pipe.journal.read(anchor)
            if key not in table and len(table) >= MAX_REFERENCES:
                table.popitem(last=False)
            item = _Reference(tip, tip, body["generation"], pipe.tip, selected)
            table[key] = item
        while item.cursor != anchor:
            if self.remaining <= self.reserve or item.cursor is None:
                return item
            self.remaining -= 1
            body = pipe.journal.read(item.cursor)
            if body["generation"] < item.generation:
                item.cursor = None
                return item
            item.cursor = body["previous"]
        return item

    def _hint(self, pipe, row, item):
        report = row.get("_report")
        if not report and row.get("catchup_status") == "declined":
            report = row.get("history_tip"), row.get("study_failed")
        if not report or item.tip == pipe.tip:
            return
        candidate, topics = report
        if (not _id(candidate) or not isinstance(topics, list)
                or not 0 < len(topics) <= len(self.guard.items)
                or not all(type(k) is str and k in self.guard.items for k in topics)
                or len(set(topics)) != len(topics)):
            return
        if item.refusal and candidate == item.refusal[0]:
            return
        # A name alone is never a threshold. Even for practice require the
        # exact declined descendant on our verified branch, after selection.
        cursor = item.checking[1] if item.checking and item.checking[0] == candidate else pipe.tip
        while cursor is not None:
            if self.remaining <= self.reserve:
                item.checking = candidate, cursor
                return
            self.remaining -= 1
            try:
                body = pipe.state if cursor == pipe.tip else pipe.journal.read(cursor)
            except FAULT:
                return  # A bad report cannot suppress independently verified limits.
            if body["generation"] <= item.selected:
                item.checking = candidate, None
                return
            if cursor == candidate:
                break
            cursor = body["previous"]
        else:
            return
        item.checking = candidate, None
        generation = body["generation"]
        if generation > item.selected and (not item.refusal or generation > item.refusal[1]):
            item.refusal = candidate, generation, tuple(topics), time.monotonic() + GRACE_SECONDS

    def _score(self, pipe, agent, tip, now):
        cache = self.measurements
        if tip not in cache and len(cache) >= 2 * MAX_REFERENCES:
            cache.popitem(last=False)
        result = cache.setdefault(tip, _Measurement())
        cache.move_to_end(tip)
        if result.scores is None and tip == pipe.tip:
            result.scores = self.guard.selected_scores(pipe.state)
        if result.scores is not None or self.measured or now < result.retry:
            return result
        self.measured = True
        result.retry = now + RETRY_SECONDS
        result.missing = None
        try:
            body = pipe.journal.read(tip)
            records = getattr(pipe, "study_records", None)
            if records is not None:
                # The caller already proved this exact anchor on the selected
                # branch. A remote signature or a score for a nearby height
                # cannot stand in for our own measurement.
                try:
                    result.scores = records.read(pipe, tip)
                except FAULT:
                    pass
            if result.scores is None:
                result.scores = _measure(pipe, body, self.layers) if self.layers else _measure(pipe, body)
                if records is not None and self.layers:
                    try:
                        records.save(pipe, tip, result.scores)
                    except FAULT:
                        pass  # The independent in-memory measurement remains valid.
            for digest in body["digests"]:
                self.layers.pop(digest, None)
        except _MissingLayer as exc:
            if tip == getattr(self.guard, "baseline_tip", None) and self.guard.limits:
                # StudyGuard.open already authenticated this computer's
                # original baseline, including the exam and probe binding.
                result.scores = dict(self.guard.limits)
                return result
            result.missing = index = exc.args[0]
            self.request = (agent, tip, index, result.attempts)
            result.attempts += 1
        except FAULT:
            pass  # A failed check is never a measured reference.
        return result

    @staticmethod
    def _budget(pipe):
        return min(16 * MIB, pipe.worker.budget // 4)

    def fetch(self, pool):
        """One short, optional shared/read per heartbeat, never on a lesson."""
        if not self.fetching.acquire(blocking=False):
            return
        try:
            request = self.request
            if not request or self.received:
                return
            self.request = None
            agent, tip, index, attempt = request
            peers = pool.members()
            if agent not in peers:
                return
            holders = [agent, *sorted(peers.keys() - {agent})]
            body = pool.pipe.journal.read(tip)
            config = checked_config(body["config"])
            size = weight_bytes(config, index)
            if size > self._budget(pool.pipe):
                return
            digest = body["digests"][index]
            meta = dict(config=body["config"], index=index, digest=digest)
            ack, raw = pool.call(holders[attempt % len(holders)], "read", meta, timeout=12)
            if (ack.get("digest") == digest and size <= len(raw) <= size + 4096
                    and len(raw) <= self._budget(pool.pipe) and content(raw) == digest):
                Stage(config, index, raw)
                self.received = tip, digest, raw
        except FAULT:
            pass  # Retry another holder after backoff, without blocking adoption.
        finally:
            self.fetching.release()

    def _receive(self, pipe):
        if self.received:
            tip, digest, raw = self.received
            self.received = None
            if tip in self.measurements:
                self.layers[digest] = raw
                self.measurements[tip].retry = 0.
        while self.layers and sum(map(len, self.layers.values())) > self._budget(pipe):
            self.layers.popitem(last=False)

    def update(self, pipe, peers, verified, *, eligible=True):
        guard = pipe.study_guard
        self.details = {}
        self.status = None
        if guard is None:
            # Book-only readers can test their own proposals without
            # creating a local baseline or opting in to extra subjects.
            guard = getattr(pipe, "network_guard", None)
            if guard is None:
                if not pipe.worker.training or not any(_id(row.get("study_anchor")) for row in peers.values()):
                    return
                guard = pipe.network_guard = StudyGuard.for_measurement(pipe)
                guard.limits = {}
        self.guard = guard
        guard.network_limits, guard.network_ceilings, guard.recovery_topics = {}, {}, ()
        now = time.monotonic()
        if not eligible:
            if peers:
                self.status = dict(state="waiting", peers=len(peers), subjects=[])
            return
        self._receive(pipe)
        self.remaining, self.measured = 256, False
        limits, hints, details = {}, set(), {}
        oldest = waiting = pipe.state["generation"]
        count = pending = offline = missing = errors = 0
        estimated = False
        interested = ((agent, row) for agent, row in peers.items()
                      if _id(row.get("study_anchor")) or _id(row.get("_retention")))
        rows = list(islice(interested, MAX_REFERENCES))
        for (agent, anchor), item in list(self.references.items()):
            # A change of explicit baseline or a conflicting branch
            # invalidates any right to reuse the former offline objective.
            if agent in peers and (peers[agent].get("study_anchor") != anchor
                                   or peers[agent]["tip"] not in verified and peers[agent]["tip"] != pipe.tip):
                item.expires = 0.
            if (agent not in peers and item.expires > now and item.head in (pipe.tip, pipe.state["previous"])
                    and len(rows) < MAX_REFERENCES):
                rows.append((agent, dict(tip=item.tip, study_anchor=anchor)))
        for index, (agent, row) in enumerate(rows):
            # One long or fabricated report must not starve another
            # participant's baseline proof on every refresh.
            self.reserve = self.remaining - self.remaining // (len(rows) - index)
            tip = row["tip"]
            live = agent in peers
            if live and tip != pipe.tip and tip not in verified:
                continue
            anchor = row.get("study_anchor")
            legacy = not _id(anchor)
            if legacy:
                anchor = row.get("_retention")
                if not _id(anchor):
                    continue
            pending += 1
            detail = dict(retention="waiting")
            details[agent] = (tip, row.get("study_anchor"), detail)
            try:
                selected = (verified.get(tip, pipe.state["generation"]) if live
                            else self.references[agent, anchor].selected)
                waiting = min(waiting, selected)
                item = self._reference(pipe, agent, tip, anchor, selected)
                if item.cursor != anchor:
                    continue
                if live and not legacy:
                    item.expires = now + GRACE_SECONDS
                    self._hint(pipe, row, item)
                if not live:
                    offline += 1
                if not legacy:
                    detail["study_anchor"] = item.generation
                if item.refusal and item.refusal[3] > now:
                    detail.update(rejected_generation=item.refusal[1], study_failed=_names(item.refusal[2]))
                result = self._score(pipe, agent, anchor, now)
                proxy = legacy
                revision = item.generation
                if result.scores is None:
                    if result.missing is not None:
                        missing += 1
                        detail["retention"] = "missing"
                    elif result.retry:
                        errors += 1
                        detail["retention"] = "retry"
                    if item.refusal and item.refusal[3] > now:
                        hints.update(item.refusal[2])
                    # Pin the proxy through rejoin. Moving its target with each
                    # new selection could gradually undo the entire recovery.
                    if (not item.fallback and tip != anchor
                            and (result.missing is not None or result.retry and tip != pipe.tip)):
                        item.fallback = tip, selected
                    if not item.fallback:
                        continue
                    fallback, revision = item.fallback
                    result = self._score(pipe, agent, fallback, now)
                    proxy = True
                    if result.scores is None:
                        continue
                detail["retention"] = "estimated" if proxy else "measured"
                pending -= 1
                count += 1
                estimated |= proxy
                oldest = min(oldest, revision)
                for k, score in result.scores.items():
                    limits[k] = min(limits.get(k, score), score)
                    if proxy:
                        ceilings = guard.network_ceilings
                        ceilings[k] = min(ceilings.get(k, score), score)
            except FAULT:
                continue
        self.details = details
        if not (count or pending):
            if any(row["tip"] != pipe.tip and row["tip"] in verified for row in peers.values()):
                self.status = dict(state="waiting", peers=len(peers), subjects=[])
            return
        # A temporary inability to score the current model cannot remove
        # a known limit. The proposal gate will require a fresh measurement.
        guard.network_limits = limits
        scores = guard.selected_scores(pipe.state)
        if limits and scores is None:
            try:
                scores = guard.measure(pipe, pipe.state)
            except FAULT:
                errors += 1
                limits = {}
        deficits = StudyGuard.recovery_excess(guard, scores) if limits else {}
        guard.recovery_topics = tuple(sorted(set(deficits) | hints, key=lambda k: (-deficits.get(k, 0.), k)))
        if limits:
            state = "recovering" if deficits else "protected"
        else:
            state = "retry" if errors else "waiting"
            if missing or hints:
                state = "missing" if missing else "guidance"
        self.status = dict(state=state, peers=count if limits else count + pending, pending=pending,
                           estimated=estimated, subjects=_names(deficits or sorted(hints)),
                           revision=oldest if limits else waiting, offline=offline, missing=missing,
                           practice=_names(sorted(hints)))
