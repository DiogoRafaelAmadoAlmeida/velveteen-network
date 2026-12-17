"""Rotation of reviewed readers for local evolution, independent of peer availability."""
from __future__ import annotations

import time

from . import catalog
from .checkpoint_sync import _durable_json
from .language_data import check_source_online
from .learning_control import read

READERS = tuple(catalog.SPLITS)
LIMIT = 512 * 1024
RATE = 256 * 1024


def title(key):
    return catalog.RESOURCES[key]["title"]


class ReaderRotation:
    """One explicitly started session. The caller holds the evolution owner lock.

    The cursor is scheduling information only. It cannot change a model, select a
    URL, add a book to the catalog or grant consent. A rejected candidate also
    advances the rotation so a difficult book cannot block the next one.
    """
    def __init__(self, root):
        self.cache = root / "readers"
        self.path = root / "reading.json"
        if self.cache.is_symlink() or self.path.is_symlink():
            raise ValueError("Invalid local reading workspace.")
        saved = read(self.path, {"catalog": catalog.CATALOG_HASH, "next": READERS[0],
                                 "rounds": dict.fromkeys(READERS, 0)})
        if (not isinstance(saved, dict) or saved.get("catalog") != catalog.CATALOG_HASH
                or saved.get("next") not in READERS or not isinstance(saved.get("rounds"), dict)
                or set(saved["rounds"]) != set(READERS)
                or any(type(n) is not int or n < 0 for n in saved["rounds"].values())):
            raise ValueError("Cannot verify local reading progress. Check the saved reading file.")
        self.index = READERS.index(saved["next"])
        self.rounds = saved["rounds"]
        self.verified = set()
        self.failures = {}
        self.retry_at = {}
        self.warnings = {}
        self.contacted = False
        self.offline = False
        self.current = None

    def _progress(self, key, status):
        warning = " ".join(self.warnings.values())
        if self.offline:
            warning = ("Mirror unavailable. Using verified local copies. " + warning).strip()
        completed = sum(self.rounds.values())
        return dict(key=key, title=title(key), status=status, completed=completed,
                    round=completed + 1, total=len(READERS), available=len(self.verified),
                    warning=warning)

    def acquire(self, cancel, report):
        """Return verified data, or a retry delay if no book is usable right now."""
        for offset in range(len(READERS)):
            if cancel.is_set():
                raise InterruptedError
            key = READERS[(self.index + offset) % len(READERS)]
            if time.monotonic() < self.retry_at.get(key, 0):
                continue
            raw = self.cache / f"gutenberg-{catalog.RESOURCES[key]['ebook_id']}.txt"
            prepared = self.cache / ("alice" if key == "pg-alice-11" else key)
            cached = raw.exists() or prepared.exists()
            self.current = self._progress(key, "checking" if cached else "downloading")
            report(self.current)
            if cancel.is_set():
                raise InterruptedError
            try:
                # The first GET doubles as the session's connectivity check.
                # On a warm start use one HEAD, never a repeated ebook download.
                if cached and not self.contacted:
                    self.offline = not check_source_online(key)
                self.contacted = True
                if cancel.is_set():
                    raise InterruptedError
                data = catalog.acquire_reader(self.cache, key, LIMIT, cancel, RATE)
            except InterruptedError:
                raise
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                if cancel.is_set():
                    raise InterruptedError from error
                self.verified.discard(key)
                invalid = not isinstance(error, OSError)
                self.failures[key] = min(6, self.failures.get(key, 0) + 1)
                delay = min(300, 10 * 2 ** (self.failures[key] - 1))
                self.retry_at[key] = time.monotonic() + delay
                reason = "did not pass verification" if invalid else "is unavailable"
                self.warnings[key] = f"{title(key)} {reason}."
                self.current = self._progress(key, "invalid" if invalid else "retrying")
                report(self.current)
                continue
            if cancel.is_set():
                raise InterruptedError
            self.verified.add(key)
            self.warnings.pop(key, None)
            self.failures.pop(key, None)
            self.retry_at.pop(key, None)
            if not cached:
                self.offline = False
            self.current = self._progress(key, "cached" if cached else "downloaded")
            return data, 0
        return None, max(1, min(self.retry_at.values()) - time.monotonic())

    def complete(self):
        key = self.current["key"]
        self.rounds[key] += 1
        self.index = (READERS.index(key) + 1) % len(READERS)
        _durable_json(self.path, dict(catalog=catalog.CATALOG_HASH,
                                     next=READERS[self.index], rounds=self.rounds))
        self.current = dict(self.current, completed=sum(self.rounds.values()))
