"""Small, reproducible public plain-text units. No text is learned from a user."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from . import enrollment as en, formal_lessons, language_lessons, modern_lessons
from .dataset import PreparedDataset

TITLES = {
    "mathematics": "Mathematics",
    "science": "Science",
    "programming": "Programming",
    "contemporary": "Contemporary knowledge",
    "languages": "Languages",
    "dialogue": "Dialogue and reasoning",
}
SUBJECTS = tuple(TITLES)
EDITION = "velveteen-public-lessons-v1"
GENERATED = 4096
UNIT = 16
REFERENCE = (
    "After the last train had left, Clare unfolded her letter and read the first line again.",
    "The farmer put his lantern on the wall. A little light fell across the snowy road.",
    "The tide had gone out while they slept, leaving a silver path between the rocks.",
    "We have walked all this way, said the girl, and I have yet to see the sea.",
    "In the morning the parcel was still on the step, tied with a narrow green ribbon.",
    "I knew his voice at once, though it was years since he had called at our door.",
    "Her father closed the book and looked up. Someone was playing in the next room.",
    "The old clock stood silent in the hall until a visitor found the missing key.",
)


def bank(subject):
    if subject in formal_lessons.DOMAINS:
        return formal_lessons, GENERATED
    if subject in language_lessons.DOMAINS:
        return language_lessons, GENERATED
    if subject == "contemporary":
        return modern_lessons, modern_lessons.TRAIN_COUNT
    raise ValueError("unknown study subject")


@lru_cache(maxsize=1)
def probes():
    # Keep these fixed across training, peer adoption and restarts.
    examples = {"literature": REFERENCE}
    for topic in SUBJECTS:
        module, count = bank(topic)
        examples[topic] = tuple(module.lesson(topic, i) for i in range(count, count + 8))
    return examples


@dataclass(frozen=True)
class Unit:
    topic: str
    number: int
    count: int
    data: PreparedDataset


@lru_cache(maxsize=12)
def unit(topic, number):
    module, count = bank(topic)
    units = (count + UNIT - 1) // UNIT
    if type(number) is not int or not 0 <= number < units:
        raise ValueError("invalid study unit")
    indices = range(number * UNIT, min(count, (number + 1) * UNIT))
    docs = [module.lesson(topic, i) for i in indices]
    reserved = list(probes()[topic])
    if (len(set(docs)) != len(docs) or any(not text.strip() or len(text.encode()) > 1024 for text in docs)
            or any(set(docs).intersection(held) for held in probes().values())):
        raise ValueError("invalid or overlapping public lesson")
    title = f"Velveteen public lessons v1 / {TITLES[topic]} / unit {number + 1}"
    sources = []
    if topic == "contemporary":
        title += " / " + modern_lessons.SNAPSHOT_DATE
        sources = [modern_lessons.source_url(i) for i in indices]
    # The prompt text, answer and source references are covered by the signed
    # manifest hash. Only IDs, attribution and counts enter shared history.
    manifest = dict(version=EDITION, source=title, subject=topic, unit=number, references=sources,
                    license="CC0-1.0 (original Velveteen lesson text)",
                    train=en.digest(docs), validation=en.digest(reserved))
    manifest["dataset_id"] = en.digest(manifest)
    return Unit(topic, number, units, PreparedDataset(docs, reserved, manifest))
