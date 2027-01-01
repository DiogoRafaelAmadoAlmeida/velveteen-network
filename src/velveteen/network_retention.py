"""Retention guidance from live Holochain peers. No remote score is trusted."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from types import SimpleNamespace
import time

from .generations import _id
from .model_parallel import FAULT
from .parallel_layers import Stage
from .parallel_worker import checked_config
from .study_guard import StudyGuard
from .study_material import TITLES


def _names(topics):
    return [TITLES.get(k, "Literature") for k in topics]


def _measure(pipe, body):
    """Stream only local, content-checked stages, including for a shallower ancestor."""
    config = checked_config(body["config"])

    def read(index, digest, hosts):
        if body["digests"][index] != digest:
            raise ValueError("unrelated reference layer")
        return pipe.worker.read(pipe.space, digest)

    state = dict(body, placements=[[] for _ in body["digests"]])
    ref = SimpleNamespace(config=config, tokenizer=pipe.tokenizer, state=state, _read=read,
                          _local=lambda s: Stage(config, 0, read(0, s["digests"][0], [])))
    return StudyGuard.for_measurement(ref).measure(ref, state)


@dataclass
class _Reference:
    tip: str
    cursor: str | None
    generation: int
    head: str
    scores: dict | None = None
    retry: float = 0.


class NetworkRetention:
    """One bounded cache of measurements, never copies of old weights.

    The pool calls update only for a verified current group. Work on old
    journals is incremental so even an arbitrary advertised reference cannot
    trigger an unbounded replay in the lesson path.
    """

    def __init__(self):
        self.recent = ()
        self.references = OrderedDict()
        self.status = None
        self.declined = None

    def observe(self, tip):
        if not self.recent or self.recent[-1] != tip:
            self.recent = (*self.recent[-127:], tip)

    def remember(self, row, previous):
        """Keep a refusal through subsequent checking heartbeats on this lease only."""
        row = dict(row)
        row.pop("_retention", None)
        if previous and "_retention" in previous:
            row["_retention"] = previous["_retention"]
        if (row.get("catchup_status") == "declined" and row.get("history_tip") in self.recent
                and row["tip"] != row.get("history_tip")):
            row["_retention"] = row["tip"]
        return row

    def refusal(self, pipe, tip, body):
        guard = pipe.study_guard
        topics = guard.failed.get(tuple(body["digests"]), ())
        self.declined = (pipe.tip, tip, topics)
        self.status = dict(state="declined", peers=1, estimated=False, subjects=_names(topics),
                           revision=body["generation"])

    def advertise(self, pipe, row):
        guard = pipe.study_guard
        if guard and guard.baseline_tip:
            row["study_anchor"] = guard.baseline_tip
            if (self.declined and self.declined[:2] == (row["tip"], row.get("history_tip"))
                    and row.get("catchup_status") == "declined"):
                row["study_failed"] = list(self.declined[2])

    def _reference(self, pipe, agent, tip, anchor):
        # Both endpoints of the walk are exact digests. A reference must
        # belong to this participant's verified history, not just have an
        # earlier generation. Reuse proofs only on the same chain.
        table = self.references
        key = agent, anchor
        item = table.get(key)
        # A lagging peer can jump hundreds of revisions to rejoin. Its old
        # selected revision was already proven on our head. Don't drop that
        # protection for one or more lessons while it finishes catching up.
        rejoined = item and tip == pipe.tip and item.head in (pipe.tip, pipe.state["previous"])
        if item and (item.tip == tip or rejoined):
            table.move_to_end(key)
            item.tip = tip
            item.head = pipe.tip
        else:
            body = pipe.journal.read(anchor)
            if key not in table and len(table) >= 32:
                table.popitem(last=False)
            item = _Reference(tip, tip, body["generation"], pipe.tip)
            table[key] = item
        if item.scores is not None or time.monotonic() < item.retry:
            return item
        while item.cursor != anchor:
            if self.remaining <= 0 or item.cursor is None:
                return item
            self.remaining -= 1
            body = pipe.journal.read(item.cursor)
            if body["generation"] < item.generation:
                item.cursor = None
                return item
            item.cursor = body["previous"]
        if anchor == pipe.tip:
            item.scores = pipe.study_guard.selected_scores(pipe.state)
        if item.scores is None:
            item.scores = next((r.scores for (_, key), r in table.items() if key == anchor and r.scores), None)
        if item.scores is None and not self.measured:
            self.measured = True
            item.retry = time.monotonic() + 60
            try:
                item.scores = _measure(pipe, pipe.journal.read(anchor))
            except FAULT:
                pass  # Compacted or distributed. Only guidance is possible for now.
        return item

    def update(self, pipe, peers, verified):
        guard = pipe.study_guard
        self.status = None
        if guard is None:
            return
        guard.network_limits, guard.recovery_topics = {}, ()
        if not peers:
            return
        self.remaining, self.measured = 256, False
        limits, hints = {}, set()
        oldest = waiting = pipe.state["generation"]
        count = pending = 0
        estimated = False
        for agent, row in peers.items():
            if count + pending == 32:
                break
            tip = row["tip"]
            if tip != pipe.tip and tip not in verified:
                continue
            anchor = row.get("study_anchor")
            legacy = not _id(anchor)
            if legacy:
                # The published 0.1.14 reader sends only a rejection. Its
                # selected model is a proxy, never proof of its private limits.
                anchor = row.get("_retention")
                if not _id(anchor):
                    continue
            pending += 1
            waiting = min(waiting, verified.get(tip, pipe.state["generation"]))
            try:
                reference = self._reference(pipe, agent, tip, anchor)
            except FAULT:
                continue
            if reference.cursor != anchor:
                continue
            if reference.scores is None:
                # Only a current, directly authenticated refusal can request
                # practice when the verified reference has no local weights.
                failed = row.get("study_failed")
                if (not legacy and row.get("catchup_status") == "declined"
                        and row.get("history_tip") == pipe.tip and isinstance(failed, list)
                        and len(failed) <= len(guard.items) and all(type(k) is str and k in guard.items for k in failed)):
                    hints.update(failed)
                continue
            pending -= 1
            count += 1
            estimated |= legacy
            oldest = min(oldest, reference.generation)
            for k, score in reference.scores.items():
                limits[k] = min(limits.get(k, score), score)
        if not (count or pending):
            return
        scores = guard.selected_scores(pipe.state)
        if limits and scores is None:
            try:
                scores = guard.measure(pipe, pipe.state)
            except FAULT:
                limits = {}
        deficits = guard.excess(scores, limits) if limits else {}
        guard.recovery_topics = tuple(sorted(set(deficits) | hints, key=lambda k: (-deficits.get(k, 0.), k)))
        guard.network_limits = limits
        if limits:
            self.status = dict(state="recovering" if deficits else "protected", peers=count, pending=pending,
                               estimated=estimated, subjects=_names(deficits), revision=oldest)
        else:
            self.status = dict(state="guidance" if hints else "waiting", peers=count + pending,
                               estimated=False, subjects=_names(sorted(hints)), revision=waiting)
