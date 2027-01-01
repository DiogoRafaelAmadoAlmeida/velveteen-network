"""Local desktop reading policy. Only verified training splits can supply practice."""
from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from .book_discovery import CACHE_COUNT
from .book_progress import Cursor
from .dataset import PreparedDataset
from .evolution import _checked_reader, _provenance
from .parallel_worker import MIB
from .study_material import SUBJECTS, TITLES, unit
from .study_progress import Lesson


INTERVAL = 16
MIN_AGE = 24
BAND = 32
MAX_CONTEXT = 256


def _meter():
    return dict(attempts=0, accepted=0, gain=0., seconds=0.)


def _add(row, gain, seconds):
    row["attempts"] += 1
    row["accepted"] += int(gain > 0)
    row["gain"] += gain
    row["seconds"] += seconds


def _summary(row):
    return dict(row, per_hour=row["gain"] * 3600 / row["seconds"] if row["seconds"] else None)


def _fits(pipe, length):
    """Bound extended attention and recomputation independently of the weight cache."""
    cfg, worker = pipe.config, pipe.worker
    if (length > min(MAX_CONTEXT, 4 * cfg.context_length) or not pipe.ready
            or any(row != [pipe.owner] for row in pipe.state["placements"])):
        return False
    tape = cfg.n_layers * (4 * length * cfg.d_model + 1024)
    attention = length ** 2 * cfg.n_heads
    hidden = length * cfg.d_model * cfg.ff_multiplier
    working = tape + 4 * (8 * attention + 16 * hidden)
    with worker.lock:
        reserved = sum(len(data) for _, data in worker.tapes.values())
        return (attention <= 8 * MIB and hidden <= 8 * MIB and tape + reserved <= worker.tape_budget
                and working <= min(128 * MIB, worker.budget - worker.current_bytes))


@dataclass(frozen=True)
class Practice:
    mode: str
    page: Cursor
    rate: float
    tokens: Tensor
    material: PreparedDataset
    source: dict
    topic: str | None

    def window(self, width):
        # Reuse the tail masking and padding of first-pass training.
        return Lesson(self.topic, self.page, self.rate, 0, 0, 0, self.tokens).window(width)


class ReadingPlan:
    """The enclosing signed health file binds the policy to this reader and head.

    Store at most one rejected and one accepted offset per recent source.
    Never put tokens, training documents or weights in the scheduler.
    """

    def __init__(self, state=None):
        self.state = state or dict(fresh=0, slot=0, sources={}, modes={}, level=1, band=_meter(),
                                   previous=None, last=None)

    def report(self):
        s = self.state
        if not s["last"]:
            return None
        rows = sorted(s["sources"].values(), key=lambda r: -r["seen"])
        return dict(last=s["last"], fresh=s["fresh"], interval=INTERVAL,
                    modes={k: _summary(v) for k, v in s["modes"].items()},
                    sources=[dict(name=r["name"], **_summary(r["meter"])) for r in rows])

    def prefix(self, pipe, tokens, start):
        """Use only the preceding text of this book split or this public unit."""
        width = pipe.config.context_length
        level = self.state["level"]
        while level > 1:
            count = min(start, (level - 1) * width, MAX_CONTEXT - width)
            if count > 0 and _fits(pipe, width + count):
                return tokens[start - count:start].unsqueeze(0)
            level -= 1
        return None

    def _adapt(self, width, used, gain, seconds):
        s = self.state
        if used != width * s["level"]:
            return  # A resource fallback or short prefix cannot judge this length.
        band = s["band"]
        _add(band, gain, seconds)
        if band["attempts"] < BAND:
            return
        rate = band["gain"] / band["seconds"]
        previous = s["previous"]
        if s["level"] > 1 and (not rate or previous is not None and rate < .8 * previous):
            s["level"] -= 1
            s["previous"] = None
        elif (s["level"] + 1) * width <= MAX_CONTEXT and s["level"] < 4 and rate:
            s["level"] += 1
            s["previous"] = rate
        s["band"] = _meter()

    def record(self, page, title, topic, dataset, result, seconds, width, used, practice=None):
        """Observe only a completed attempt after any ordinary cursor has committed."""
        s = self.state
        mode = practice.mode if practice else "fresh"
        key = topic or str(page.number)
        name = TITLES[topic] if topic else title
        gain = result["before"] - result["after"] if result["accepted"] else 0.
        row = s["sources"].setdefault(key, dict(name=name, meter=_meter(), served=0))
        _add(row["meter"], gain, seconds)
        _add(s["modes"].setdefault(mode, _meter()), gain, seconds)
        if practice:
            row.pop(mode)
            row["served"] = s["slot"] = s["fresh"]
        else:
            s["fresh"] += 1
            self._adapt(width, used, gain, seconds)
        if gain and mode != "review" and "review" not in row:
            kind = "review"
        elif not gain and not practice:
            kind = "retry"
        else:
            kind = None
        if kind:
            row[kind] = dict(number=page.number, position=page.position, dataset=dataset,
                             rate=result["lr"], at=s["fresh"])
        row["seen"] = s["fresh"]
        books = [k for k in s["sources"] if k not in SUBJECTS]
        if len(books) > CACHE_COUNT:
            del s["sources"][min(books, key=lambda k: s["sources"][k]["seen"])]
        s["last"] = dict(mode=mode, name=name, context=used, width=width, rate=result["lr"],
                         accepted=result["accepted"], position=page.position)

    def choose(self, books, pipe, mixed, ceiling, tokenize, cancel):
        """Reserve at most one extra step per interval. Never redirect a fresh cursor."""
        s = self.state
        n = s["fresh"]
        if n < 2 * INTERVAL or n % INTERVAL or n == s["slot"]:
            return None
        mode = "retry" if (n // INTERVAL) % 2 == 0 else "review"

        def priority(key):
            row = s["sources"][key]
            meter = row["meter"]
            # Discount small samples. Every third slot of either kind favours
            # the longest wait, even for a source with no accepted update.
            score = meter["gain"] / (meter["seconds"] + 30.)
            fair = (n // (2 * INTERVAL)) % 3 == 0
            return (row["served"] if fair else -score, row["served"], key)

        for key in sorted(s["sources"], key=priority):
            item = s["sources"][key].get(mode)
            topic = key if key in SUBJECTS else None
            if not item or (topic and not mixed):
                continue
            age = n - item["at"]
            if mode == "review" and age < MIN_AGE:
                continue
            rate = min(ceiling, item["rate"])
            if mode == "retry":
                # Try a smaller step on overshoot, or a modest increase at the floor.
                rate = max(1e-5, rate / 2) if rate > 1e-5 else min(ceiling, rate * 1.25)
                if rate == item["rate"] or age > 4 * INTERVAL:
                    continue
            number, position = item["number"], item["position"]
            if topic:
                data = unit(topic, number).data
                if any(not set(data.train_documents).isdisjoint(h.validation_documents) for h in books.holdouts):
                    continue
                source = dict(dataset=data.manifest["dataset_id"], provenance=_provenance(data))
            else:
                cached = books._from_cache(number)
                if cached is None:
                    continue
                data, source = _checked_reader(cached, books.holdouts, pipe.root, pipe.owner)
            if source["dataset"] != item["dataset"]:
                continue
            tokens = tokenize(pipe.tokenizer, data.train_documents, cancel)
            total = tokens.numel() - 1
            width = pipe.config.context_length
            if not 0 <= position < total or position % width or (not topic and total < width):
                continue
            page = Cursor(number, item["dataset"], position, total, position // width, 0)
            return Practice(mode, page, rate, tokens, data, source, topic)
        return None
