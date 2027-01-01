"""Bounded signed activity reports. Never inputs to scoring, placement or growth."""
from __future__ import annotations

import json
import math
from threading import Lock

from . import enrollment as en
from .checkpoint_sync import _durable_json
from .generations import _id


DOMAIN = "velveteen-reader-totals-v1"
MAX_READERS = 32
MAX_FILE = 32768
ERRORS = (OSError, ValueError, RuntimeError, TypeError, KeyError, OverflowError, AttributeError)


def _safe(path):
    return not (path.parent.is_symlink() or path.is_symlink() or path.exists() and
                (not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size > MAX_FILE))


class ReaderTotals:
    """Keep the highest valid cumulative report per reader, including offline readers."""

    def __init__(self, pipe):
        self.lock = Lock()
        self.path = pipe.root / "reader-totals.json"
        self.owner, self.space = pipe.owner, pipe.space
        self.rows = {}
        self.unsaved = self.limited = False
        try:
            if self.path.exists():
                if not _safe(self.path):
                    raise ValueError("unsafe activity file")
                self.merge(json.loads(self.path.read_bytes()), restoring=True)
        except ERRORS:
            self.unsaved = True

    def _valid(self, row, old):
        if row.keys() != {"body", "signature"}:
            return False
        body = row["body"]
        if body.keys() != {"author", "genesis", "attempts", "accepted", "seconds", "gain"}:
            return False
        attempts, wins = body["attempts"], body["accepted"]
        seconds, gain = body["seconds"], body["gain"]
        if not (_id(body["author"]) and body["genesis"] == self.space
                and type(attempts) is type(wins) is int and 0 < attempts <= 10**12 and 0 <= wins <= attempts
                and type(seconds) in (float, int) and 1e-6 <= seconds <= 10**12
                and type(gain) in (float, int) and 0 <= gain <= wins * 1e6):
            return False
        if old is not None:
            extra = attempts - old["attempts"]
            if (extra <= 0 or not 0 <= wins - old["accepted"] <= extra or seconds <= old["seconds"]
                    or gain < old["gain"] or wins == old["accepted"] and gain != old["gain"]):
                return False
        return en.signer(row["signature"], DOMAIN, body) == body["author"]

    def _save(self):
        try:
            if not _safe(self.path) or not _safe(self.path.with_suffix(".tmp")):
                raise ValueError("unsafe activity file")
            _durable_json(self.path, list(self.rows.values()))
            self.unsaved = False
        except ERRORS:
            self.unsaved = True

    def merge(self, reports, *, restoring=False):
        if not isinstance(reports, list) or len(reports) > MAX_READERS:
            return
        with self.lock:
            changed = False
            for row in reports:
                try:
                    author = row["body"]["author"]
                    if not self._valid(row, self.rows.get(author, {}).get("body")):
                        continue
                    # Leave room for the first local reading, even after a large relay.
                    if (author != self.owner and author not in self.rows and
                            len(self.rows) - int(self.owner in self.rows) >= MAX_READERS - 1):
                        self.limited = True
                        continue
                    self.rows[author] = dict(body=row["body"].copy(), signature=row["signature"])
                    changed = True
                except ERRORS:
                    continue  # Malformed optional telemetry cannot invalidate membership.
            if changed and not restoring:
                self._save()

    def record(self, pipe, result, seconds):
        with self.lock:
            old = self.rows.get(self.owner, {}).get("body", {})
            gain = result["before"] - result["after"] if result["accepted"] else 0.
            body = dict(author=self.owner, genesis=self.space, attempts=old.get("attempts", 0) + 1,
                        accepted=old.get("accepted", 0) + int(result["accepted"]),
                        gain=old.get("gain", 0.) + gain, seconds=old.get("seconds", 0.) + seconds)
            try:
                row = dict(body=body, signature=en.sign(pipe.key, DOMAIN, body))
                if not self._valid(row, old or None):
                    raise ValueError("invalid local counters")
                self.rows[self.owner] = row
                self._save()
            except ERRORS:
                self.unsaved = True

    def export(self):
        with self.lock:
            return [dict(body=row["body"].copy(), signature=row["signature"]) for row in self.rows.values()]

    def report(self):
        with self.lock:
            values = [row["body"] for row in self.rows.values()]
            attempts = sum(v["attempts"] for v in values)
            seconds = math.fsum(v["seconds"] for v in values)
            gain = math.fsum(v["gain"] for v in values)
            return dict(readers=len(values), attempts=attempts, accepted=sum(v["accepted"] for v in values),
                        seconds=seconds, gain=gain, per_hour=gain * 3600 / seconds if seconds else None,
                        per_thousand=gain * 1000 / attempts if attempts else None,
                        unsaved=self.unsaved, limited=self.limited)
