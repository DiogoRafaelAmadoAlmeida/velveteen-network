"""Offline checks for the reviewed contemporary snapshot and its study split."""

from hashlib import sha256
from urllib.parse import urlsplit

import pytest

from velveteen import modern_lessons as modern


def test_dated_original_questions_and_references_are_pinned():
    assert modern.DOMAINS == ("contemporary",)
    assert modern.LICENSE == "CC0-1.0"
    assert modern.SNAPSHOT_DATE == "2026-12-31"
    assert (modern.TRAIN_COUNT, modern.HOLDOUT_COUNT, modern.COUNT) == (72, 8, 80)
    questions = set()
    items = []
    for i in range(modern.COUNT):
        text = modern.lesson("contemporary", i)
        assert 45 <= len(text.encode()) <= 200
        question, sep, answer = text.partition("? ")
        assert sep and question and answer.strip().endswith(".")
        assert "2025" in text or "2026" in text
        questions.add(question)
        items.append(f"{text}\n{modern.source_url(i)}")
    assert len(questions) == modern.COUNT
    # Pin the order as well as the content. A refresh changes reproducible units.
    assert sha256("\n".join(items).encode()).hexdigest() == (
        "6a9f9e3efbfdb0fcb1df35dc0bb0e95eb2fff16b52e707a9b396c18b62040b47"
    )


def test_study_interleaves_subjects_and_omits_all_review_sources():
    urls = [modern.source_url(i) for i in range(modern.COUNT)]
    assert modern.SOURCES == tuple(dict.fromkeys(urls))
    for url in modern.SOURCES:
        parsed = urlsplit(url)
        assert parsed.scheme == "https" and parsed.hostname == parsed.netloc
        assert parsed.path.strip("/") and not parsed.query and not parsed.fragment
    study = urls[:modern.TRAIN_COUNT]
    review = urls[modern.TRAIN_COUNT:]
    assert len(set(study)) == 18
    assert len(set(study[:16])) == 16
    assert set(study).isdisjoint(review)
    assert {urlsplit(url).hostname for url in review} == {"www.worldathletics.org", "www.nist.gov"}


def test_citation_and_lesson_wrap_together():
    for i in range(modern.COUNT):
        later = i + modern.COUNT * 10**12
        assert modern.lesson("contemporary", later) == modern.lesson("contemporary", i)
        assert modern.source_url(later) == modern.source_url(i)


@pytest.mark.parametrize("index", [-1, True, 1.0, "0", None])
def test_invalid_indices_cannot_select_or_misattribute_a_lesson(index):
    with pytest.raises(ValueError):
        modern.lesson("contemporary", index)
    with pytest.raises(ValueError):
        modern.source_url(index)


def test_unrelated_domain_is_rejected():
    with pytest.raises(ValueError):
        modern.lesson("science", 0)
