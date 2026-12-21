"""Preserve receipts and recover complete editions with a synthetic approved mirror."""
from contextlib import closing
from unittest.mock import Mock

import pytest

import test_book_discovery as fixtures
from test_book_discovery import index, lab, mirror
from velveteen import book_discovery as books
from velveteen.book_progress import binding_for
from velveteen.book_queue import BookQueue
from velveteen.dataset import canonical_json
from velveteen.evolution import _checked_reader


def sample(lab, count=1):
    """Old one-window reader: completed attempts need not be signed model advances."""
    with closing(books.BookDiscovery(lab.head())) as old:
        data = []
        for _ in range(count):
            edition, _ = old.acquire(lab.cancel, Mock())
            data.append(edition)
            old.complete()
        return data


def coverage(queue, edition, *, completed=True):
    context = queue.context
    binding = binding_for(edition.manifest, queue.head.agent, queue.tokenizer.tokenizer_id,
                          queue.holdouts[0].manifest["dataset_id"], context)
    number = books.source.discovery_id(edition.manifest["source_id"])
    steps = 2 if completed else 1
    with queue.db:
        queue.db.execute("INSERT INTO book_coverage VALUES(?,?,?,?,?,0)",
                         (number, binding, context * steps, context * 2, steps))


def acquire(queue, lab):
    data, wait = queue.acquire(lab.cancel, Mock())
    assert data is not None and wait == 0
    return data


def test_backfill_alternates_with_new_books_across_restarts(lab, mirror, monkeypatch):
    monkeypatch.setattr(books, "CACHE_COUNT", 1)
    mirror.index.return_value = index(123, 124, 125, 126)
    evicted, cached = sample(lab, 2)
    mirror.fetch.reset_mock()
    ids = []
    for expected in [cached, None, evicted, None]:
        with closing(BookQueue(lab.head())) as queue:
            edition = acquire(queue, lab)
            if expected is not None:
                assert edition == expected
            else:
                assert edition not in (cached, evicted)
            ids.append(edition.manifest["source_id"])
            coverage(queue, edition)
            assert queue.db.execute("SELECT COUNT(*) FROM cache").fetchone() == (1,)
    assert len(set(ids)) == 4 and mirror.fetch.call_count == 3
    with closing(BookQueue(lab.head())) as queue:
        # A healthy exhausted schedule waits, even with verified complete books in cache.
        data, delay = queue.acquire(lab.cancel, Mock())
        assert data is None and 0 < delay <= 300
        mirror.now += books.REFRESH
        mirror.index.return_value = index(123, 124, 125, 126, 127)
        assert acquire(queue, lab).manifest["source_id"] == "pg-book-127"


def test_interrupted_edition_takes_priority_and_does_not_repeat_download(lab, mirror):
    edition, = sample(lab)
    mirror.fetch.reset_mock()
    with closing(BookQueue(lab.head())) as queue:
        assert acquire(queue, lab) == edition
        coverage(queue, edition, completed=False)
    mirror.now += books.REFRESH
    mirror.index.side_effect = OSError("mirror offline")
    with closing(BookQueue(lab.head())) as queue:
        assert acquire(queue, lab) == edition
        assert queue.current["status"] == "cached" and queue.current["warning"]
    mirror.fetch.assert_not_called()


def test_evicted_edition_survives_catalog_removal_and_rdf_refresh(lab, mirror, monkeypatch):
    monkeypatch.setattr(books, "CACHE_COUNT", 1)
    first, second = sample(lab, 2)
    with closing(BookQueue(lab.head())) as queue:
        coverage(queue, first, completed=False)
        coverage(queue, second)
        original = queue.db.execute("SELECT * FROM editions WHERE id=123").fetchone()
        mirror.now += books.REFRESH
        mirror.index.return_value = index(124, 125)
        monkeypatch.setattr(fixtures, "RDF", fixtures.RDF.replace(b"</rdf:RDF>", b"   </rdf:RDF>"))
        same = acquire(queue, lab)
        assert same.manifest["dataset_id"] != first.manifest["dataset_id"]
        assert same.manifest["raw_sha256"] == first.manifest["raw_sha256"]
        assert same.train_documents == first.train_documents
        assert same.validation_documents == first.validation_documents
        assert queue.db.execute("SELECT * FROM editions WHERE id=123").fetchone() == original
        assert queue.db.execute("SELECT COUNT(*) FROM book_rechecks").fetchone() == (1,)
        for data in (first, same):
            _checked_reader(data, queue.holdouts, queue.head.root, queue.head.agent)
        assert queue.db.execute("SELECT position FROM book_coverage WHERE id=123").fetchone() == (queue.context,)
    with closing(BookQueue(lab.head())) as queue:
        assert acquire(queue, lab) == same
        with queue.db:
            queue.db.execute("UPDATE book_rechecks SET proof='damaged'")
        with pytest.raises(ValueError):
            books.admission(queue.head.root, same, queue.head.agent)
        books.admission(queue.head.root, first, queue.head.agent)


@pytest.mark.parametrize("reason", ["changed", "unavailable", "removed", "split", "other_signer"])
def test_changed_or_unavailable_edition_is_deferred_without_blocking_others(lab, mirror, reason):
    mirror.index.return_value = index(123, 124)
    old, = sample(lab)
    with closing(BookQueue(lab.head())) as queue:
        coverage(queue, old, completed=False)
        with queue.db:
            queue.db.execute("DELETE FROM cache")
            if reason == "other_signer":
                key = books.load_identity(lab.head("right").identity)
                proof = books.en.sign(key, books.DOMAIN, books._book(old))
                queue.db.execute("UPDATE editions SET proof=?", (proof,))
            if reason == "split":
                queue.db.execute("UPDATE book_coverage SET dataset='different'")
        original = queue.db.execute("SELECT * FROM editions").fetchall()
        before = queue.db.execute("SELECT * FROM book_coverage").fetchall()
        fetch = mirror.fetch.side_effect

        def unavailable(number, path, cancel):
            if number == 123:
                if reason == "unavailable":
                    raise OSError("offline")
                if reason == "removed":
                    raise ValueError("metadata missing")
                if reason == "changed":
                    mirror.bodies[number] = 900
            return fetch(number, path, cancel)

        mirror.fetch.side_effect = unavailable
        if reason == "unavailable":
            assert queue.acquire(lab.cancel, Mock()) == (None, 10)
            mirror.now += 10
        assert acquire(queue, lab).manifest["source_id"] == "pg-book-124"
        assert queue.db.execute("SELECT * FROM editions WHERE id=123").fetchall() == original
        assert queue.db.execute("SELECT * FROM book_coverage").fetchall() == before
        assert queue.db.execute("SELECT id FROM book_deferred").fetchall() == [(123,)]
        assert not queue.db.execute("SELECT * FROM book_rechecks").fetchall()


def test_invalid_cache_never_creates_receipt_and_offline_does_not_train_it(lab, mirror):
    old, = sample(lab)
    with closing(BookQueue(lab.head())) as queue:
        original = queue.db.execute("SELECT * FROM editions").fetchall()
        old.train_documents[0] = "Substituted content"
        payload = canonical_json([old.manifest, old.train_documents, old.validation_documents])
        with queue.db:
            queue.db.execute("UPDATE cache SET payload=?", (payload,))
        mirror.fetch.side_effect = OSError("offline")
        assert queue.acquire(lab.cancel, Mock()) == (None, 10)
        assert queue.db.execute("SELECT * FROM editions").fetchall() == original
        assert not queue.db.execute("SELECT * FROM book_rechecks").fetchall()


def test_cancel_before_backfill_keeps_original_proof_and_attempts(lab, mirror):
    sample(lab)
    with closing(BookQueue(lab.head())) as queue:
        with queue.db:
            queue.db.execute("DELETE FROM cache")
        original = queue.db.execute("SELECT * FROM editions").fetchall()
        mirror.fetch.reset_mock()
        with pytest.raises(InterruptedError):
            queue.acquire(lab.cancel, lambda event: lab.cancel.set())
        mirror.fetch.assert_not_called()
        assert queue.db.execute("SELECT * FROM editions").fetchall() == original
        assert not queue.db.execute("SELECT * FROM book_deferred").fetchall()


def test_signed_history_is_not_a_local_coverage_or_completion_record(lab, mirror, monkeypatch):
    head = lab.head()
    with closing(books.BookDiscovery(head)) as reader:
        first = acquire(reader, lab)
    monkeypatch.setattr(head, "read", lambda: {"history": [{"body": {"book": books._book(first)}}]})
    with closing(BookQueue(head)) as queue:
        assert queue.completed == queue.discovered == 0
        assert acquire(queue, lab) == first
        assert queue.db.execute("SELECT attempts FROM editions").fetchone() == (0,)
        assert not queue.db.execute("SELECT * FROM book_coverage").fetchall()


@pytest.mark.parametrize("evidence", ["cache", "history", "new"])
def test_corrupt_primary_signature_cannot_be_replaced_by_a_new_proof(lab, mirror, monkeypatch, evidence):
    head = lab.head()
    if evidence == "new":
        with closing(BookQueue(head)) as q:
            old = acquire(q, lab)
    else:
        old, = sample(lab)
    if evidence == "history":
        event = {"author": head.agent, "body": {"book": books._book(old)}}
        monkeypatch.setattr(head, "read", lambda: {"history": [event]})
    with closing(books._database(head.root)) as db, db:
        if evidence != "cache":
            db.execute("DELETE FROM cache")
        proof, = db.execute("SELECT proof FROM editions").fetchone()
        damaged = proof[:-2] + ("01" if proof.endswith("00") else "00")
        db.execute("UPDATE editions SET proof=?", (damaged,))
    with closing(BookQueue(head)) as queue:
        assert acquire(queue, lab).manifest["source_id"] == "pg-book-124"
        assert not queue.db.execute("SELECT * FROM book_rechecks").fetchall()
        assert queue.db.execute("SELECT proof FROM editions WHERE id=123").fetchone() == (damaged,)


def test_same_text_requires_an_independent_download_after_cached_rdf_tampering(lab, mirror, monkeypatch):
    old, = sample(lab)
    with closing(BookQueue(lab.head())) as queue:
        with queue.db:
            queue.db.execute("UPDATE cache SET payload=?", (b"{}",))
        monkeypatch.setattr(fixtures, "RDF", fixtures.RDF.replace(b"</rdf:RDF>", b"   </rdf:RDF>"))
        same = acquire(queue, lab)
        assert mirror.fetch.call_count == 2 and same.train_documents == old.train_documents
        assert queue.db.execute("SELECT COUNT(*) FROM book_rechecks").fetchone() == (1,)
        assert queue.db.execute("SELECT book FROM book_originals").fetchone() == (canonical_json(books._book(old)),)


def test_changed_raw_text_cannot_be_authorized_by_rewriting_unsigned_index(lab, mirror, tmp_path):
    old, = sample(lab)
    with closing(BookQueue(lab.head())) as queue:
        mirror.bodies[123] = 900
        substitute = mirror.fetch(123, tmp_path / "substitute", lab.cancel)
        assert old.manifest["raw_sha256"] != substitute.manifest["raw_sha256"]
        digest = books.en.digest(sorted(substitute.train_documents + substitute.validation_documents))
        with queue.db:
            queue.db.execute("DELETE FROM cache")
            queue.db.execute("UPDATE editions SET digest=?,body=?", (substitute.manifest["raw_sha256"], digest))
        assert acquire(queue, lab).manifest["source_id"] == "pg-book-124"
        assert not queue.db.execute("SELECT * FROM book_rechecks").fetchall()
        books.admission(queue.head.root, old, queue.head.agent)
