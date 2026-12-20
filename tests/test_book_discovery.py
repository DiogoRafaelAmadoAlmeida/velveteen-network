"""Continuous reading with a synthetic catalog, disposable signatures and loopback API."""
from contextlib import closing
import gzip
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_discovery_source import BOOK, RDF
from test_evolution import lab, local_service
from test_evolution_readers import reader
from test_internet_learning import wait_for_phase
from test_server_streaming import _request
from velveteen import book_discovery as books, enrollment, evolution, internet_learning, language_data as source, pacing
from velveteen.dataset import canonical_json, sha256_bytes
from velveteen.identity import load_identity


HEADER = b"Text#,Type,Issued,Title,Language,Authors,Subjects,LoCC,Bookshelves\r\n"
ROW = b'%s,Text,2001-01-01,"Story, volume one",en,"Norton, Jane, 1800-1880",Fiction,PR,\r\n'


def index(*numbers):
    return gzip.compress(HEADER + b"".join(ROW % str(i).encode() for i in numbers))


def test_catalog_is_bounded_and_only_selects_fresh_numeric_book_ids(monkeypatch):
    cancel = Event()
    data = gzip.decompress(index(123, 123, 11, 21, 55, 14668, 0, "0123", "../1", "1e2", 1000000))
    for old, new in ((b"Text", b"Sound"), (b",en,", b",pt,"), (b"1880", b"1930"),
                     (b"1880", b"1880; Other, 1800-1900"), (b"Fiction", b"Medicine"),
                     (b"Story, volume one", b"The Wizard of Oz"), (b"Norton", b"Baum")):
        data += (ROW % b"124").replace(old, new)
    assert books.candidates(gzip.compress(b"\xef\xbb\xbf" + data), cancel) == {123}
    for bad in (index(11), index(123)[:-5], gzip.compress(b"unknown\n"), gzip.compress(HEADER + b"123,Text\n")):
        with pytest.raises(ValueError):
            books.candidates(bad, cancel)
    with monkeypatch.context() as m:
        m.setattr(books, "MAX_CATALOG", len(HEADER))
        with pytest.raises(ValueError):
            books.candidates(index(123), cancel)
    monkeypatch.setattr(books, "MAX_ROWS", 1)
    with pytest.raises(ValueError):
        books.candidates(index(123, 124), cancel)
    cancel.set()
    with pytest.raises(InterruptedError):
        books.candidates(index(123), cancel)


@pytest.fixture
def mirror(monkeypatch):
    """Use the real RDF, text, split and signing path. Replace only I/O and waits."""
    original = source.acquire_discovered
    responses = Mock()
    monkeypatch.setattr(source, "_mirror_bytes", responses)
    monkeypatch.setattr("urllib.request.build_opener", Mock(side_effect=AssertionError("unexpected network")))
    fake = SimpleNamespace(now=1_800_000_000, index=Mock(return_value=index(123, 124)),
                           probe=Mock(return_value=False), titles={}, bodies={})

    def fetch(number, path, cancel):
        title = fake.titles.get(number, f"Story {number}").encode()
        paragraph = f"old man in chapter {fake.bodies.get(number, number)}".encode()
        raw = BOOK.replace(b"123", str(number).encode()).replace(b"A Small Journey", title)
        raw = raw.replace(b"old man", paragraph)
        metadata = RDF.replace(b"123", str(number).encode()).replace(b"A Small Journey", title)
        metadata = metadata.replace(str(len(BOOK)).encode(), str(len(raw)).encode())
        responses.side_effect = [metadata, raw]
        instant = SimpleNamespace(is_set=cancel.is_set, wait=lambda _: cancel.is_set())
        return original(number, path, instant)

    fake.fetch = Mock(side_effect=fetch)
    monkeypatch.setattr(source, "download_book_index", fake.index)
    monkeypatch.setattr(source, "acquire_discovered", fake.fetch)
    monkeypatch.setattr(source, "check_book_online", fake.probe)
    monkeypatch.setattr(books, "time", SimpleNamespace(time=lambda: fake.now, monotonic=lambda: fake.now))
    monkeypatch.setattr(books, "SPACING", 0)
    return fake


def test_new_catalog_additions_precede_backlog_and_duplicates_are_skipped(lab, mirror, monkeypatch):
    monkeypatch.setattr(books, "CACHE_COUNT", 1)
    mirror.index.return_value = index(123, 124, 125, 126)
    mirror.titles[124] = "STORY-123!"  # Same normalized title, different body.
    mirror.bodies[125] = 123  # Different title and raw bytes, same prepared paragraphs.
    with closing(books.BookDiscovery(lab.head())) as session:
        first, _ = session.acquire(lab.cancel, Mock())
        assert first.manifest["source_id"] == "pg-book-123"
        session.complete()
        mirror.index.return_value = index(123, 124, 125, 126, 127)
        mirror.now += books.REFRESH
        for expected in (127, 126):
            novel, delay = session.acquire(lab.cancel, Mock())
            assert delay == 0 and novel.manifest["source_id"] == f"pg-book-{expected}"
            session.complete()
        assert session.acquire(lab.cancel, Mock())[0] is None
        assert session.current["completed"] == session.current["discovered"] == 3
        assert sorted(c.args[0] for c in mirror.fetch.call_args_list) == [123, 124, 125, 126, 127]
        assert mirror.index.call_count == 2
        assert session.db.execute("SELECT id FROM cache").fetchall() == [(126,)]
        assert books.admission(session.head.root, first, session.head.agent)["source_id"] == "pg-book-123"


def test_offline_upgrade_preserves_old_cursor_and_uses_only_verified_installed_books(lab, mirror, monkeypatch):
    head = lab.head()
    original = reader(lab, monkeypatch)
    legacy = internet_learning.ReaderRotation(head.root)
    (lab.root / "cache").rename(legacy.cache)
    monkeypatch.setattr(internet_learning, "check_source_online", lambda key: False)
    assert legacy.acquire(lab.cancel, Mock()) == (original, 0)
    legacy.complete()
    saved = legacy.path.read_bytes()
    mirror.index.side_effect = OSError("offline")
    with closing(books.BookDiscovery(head)) as session:
        assert session.acquire(lab.cancel, Mock()) == (original, 0)
        assert session.current["round"] == 2 and session.current["status"] == "cached"
        session.complete()
    (legacy.cache / "alice" / "train.txt").write_text("substituted")
    with closing(books.BookDiscovery(lab.head())) as session:
        assert session.completed == 2 and session.discovered == 0
        assert session.acquire(lab.cancel, Mock()) == (None, 10)
    mirror.fetch.assert_not_called()
    assert legacy.path.read_bytes() == saved


@pytest.mark.parametrize("reason", ["holdout_digest", "holdout_paragraph", "tiny_train", "tiny_validation"])
def test_unusable_book_is_skipped_before_signing(lab, mirror, reason):
    head = lab.head()
    fetch = mirror.fetch.side_effect
    holdout = head.material()[1][0]

    def unusable(number, path, cancel):
        data = fetch(number, path, cancel)
        if number == 123:
            if reason == "holdout_digest":
                data.manifest["raw_sha256"] = holdout.manifest["input_sha256"]
            else:
                split = "validation" if reason == "tiny_validation" else "train"
                docs = getattr(data, split + "_documents")
                docs[:] = [holdout.validation_documents[0] if reason == "holdout_paragraph" else "Hi."]
                data.manifest[split + "_documents"] = 1
                data.manifest[split + "_sha256"] = sha256_bytes((docs[0] + "\n").encode())
            del data.manifest["dataset_id"]
            data.manifest["dataset_id"] = enrollment.digest(data.manifest)
        return data

    mirror.fetch.side_effect = unusable
    with closing(books.BookDiscovery(head)) as session:
        data, delay = session.acquire(lab.cancel, Mock())
        assert delay == 0 and data.manifest["source_id"] == "pg-book-124"
        assert not session.db.execute("SELECT proof FROM editions WHERE id=123").fetchone()


def test_interrupted_download_and_unfinished_round_resume_same_edition(lab, mirror):
    head = lab.head()
    fetch = mirror.fetch.side_effect

    def interrupt(number, path, cancel):
        data = fetch(number, path, cancel)
        cancel.set()
        return data

    mirror.fetch.side_effect = interrupt
    with closing(books.BookDiscovery(head)) as session:
        with pytest.raises(InterruptedError):
            session.acquire(lab.cancel, Mock())
        assert not session.db.execute("SELECT id FROM editions").fetchall()
        assert not mirror.fetch.call_args.args[1].exists()
    lab.cancel.clear()
    mirror.fetch.side_effect = fetch
    with closing(books.BookDiscovery(lab.head())) as session:
        first, _ = session.acquire(lab.cancel, Mock())
        assert first.manifest["source_id"] == "pg-book-123"
    with closing(books.BookDiscovery(lab.head())) as resumed:
        assert resumed.acquire(lab.cancel, Mock()) == (first, 0)
        assert resumed.current["status"] == "cached" and resumed.current["warning"]
        assert resumed.completed == resumed.discovered == 0
        mirror.probe.assert_called_once_with(123)
        assert mirror.fetch.call_count == 2 and mirror.index.call_count == 1
        resumed.complete()
        assert resumed.acquire(lab.cancel, Mock())[0].manifest["source_id"] == "pg-book-124"


def test_signed_selection_recovers_once_after_crash_before_schedule_commit(lab, mirror, monkeypatch):
    head = lab.head()
    with closing(books.BookDiscovery(head)) as session:
        data, _ = session.acquire(lab.cancel, Mock())
        receipt = books.admission(head.root, data, head.agent)
        with pytest.raises(ValueError):
            books.admission(head.root, data, lab.head("right").agent)
        monkeypatch.setattr(evolution, "_scores", Mock(side_effect=[[5.0], [4.9]]))
        assert head.train(1, 1, lab.cancel, reader=data)["generation"] == 1
        assert head.read()["history"][0]["body"]["book"] == receipt
        # Power loss after the signed checkpoint selection but before complete().
    for _ in range(2):
        with closing(books.BookDiscovery(lab.head())) as resumed:
            assert resumed.discovered == resumed.completed == 1
    with closing(books.BookDiscovery(lab.head())) as resumed:
        assert resumed.acquire(lab.cancel, Mock())[0].manifest["source_id"] == "pg-book-124"
        assert resumed.current["round"] == 2


@pytest.mark.parametrize("damage", ["paragraph", "other_signer", "malformed"])
def test_invalid_cached_book_cannot_authorize_offline_training(lab, mirror, damage):
    with closing(books.BookDiscovery(lab.head())) as session:
        data, _ = session.acquire(lab.cancel, Mock())
        session.complete()
        with session.db:
            if damage == "other_signer":
                receipt = books.admission(session.head.root, data, session.head.agent)
                proof = enrollment.sign(load_identity(lab.head("right").identity), books.DOMAIN, receipt)
                session.db.execute("UPDATE editions SET proof=?", (proof,))
            else:
                data.train_documents[0] = "Tampered text"
                payload = canonical_json([data.manifest, data.train_documents, data.validation_documents])
                session.db.execute("UPDATE cache SET payload=?", (payload if damage == "paragraph" else b"{",))
        mirror.fetch.side_effect = OSError("offline")
        assert session.acquire(lab.cancel, Mock()) == (None, 10)
        assert not session.db.execute("SELECT id FROM cache").fetchall()
        assert session.discovered == session.completed == 1


def test_retry_backoff_offline_cache_and_healthy_catalog_exhaustion(lab, mirror):
    mirror.index.side_effect = OSError("offline")
    with closing(books.BookDiscovery(lab.head())) as session:
        for delay in (10, 20, 40, 80, 160, 300, 300):
            assert session.acquire(lab.cancel, Mock()) == (None, delay)
            mirror.now += delay - 1
            assert session.acquire(lab.cancel, Mock()) == (None, 1)
            mirror.index.assert_called_once()
            mirror.index.reset_mock()
            mirror.now += 1
        mirror.fetch.assert_not_called()
        mirror.index.side_effect = None
        first, _ = session.acquire(lab.cancel, Mock())
        session.complete()
        fetch = mirror.fetch.side_effect
        mirror.fetch.side_effect = OSError("offline")
        assert session.acquire(lab.cancel, Mock()) == (first, 0)
        assert session.current["status"] == "cached" and session.current["warning"]
        session.complete()
        assert session.discovered == 1 and session.completed == 2
        mirror.now += 10
        mirror.fetch.side_effect = fetch
        assert session.acquire(lab.cancel, Mock())[0].manifest["source_id"] == "pg-book-124"
        session.complete()
        data, wait = session.acquire(lab.cancel, Mock())
        assert data is None and 0 < wait <= 300 and session.current["status"] == "retrying"
        mirror.now += books.REFRESH
        mirror.index.side_effect = OSError("offline")
        assert session.acquire(lab.cancel, Mock()) == (first, 0)
        assert session.current["status"] == "cached" and session.current["warning"]


def test_api_requires_session_consent_advances_rejections_and_stops_when_exhausted(lab, mirror, monkeypatch):
    head = lab.head()
    before = head.read()
    mirror.index.return_value = index(11, 21, 55, 14668, 123, 124, 125, 126)
    pacer = Mock()
    pacer.decision.return_value = pacing.Pace(0, "", False)
    monkeypatch.setattr(pacing, "AdaptivePacer", lambda: pacer)
    monkeypatch.setattr(head, "space_available", lambda: True)
    monkeypatch.setattr(evolution, "_scores", lambda *args: [5.0])
    train = Mock(wraps=head.train)
    monkeypatch.setattr(head, "train", train)
    consent = dict(confirm_train=True, confirm_internet=True, confirm_discovery=True)
    with local_service(head) as (server, service):
        service.book_discovery = service.internet_education = True
        assert service.status()["book_discovery"] and not service.status()["sharing"]
        for flag, code in (("confirm_train", "training_not_confirmed"), ("confirm_internet", "internet_not_confirmed"),
                           ("confirm_discovery", "discovery_not_confirmed")):
            for value in (None, 1):
                payload = dict(consent)
                del payload[flag]
                if value:
                    payload[flag] = value
                status, _, raw = _request(server.server_port, "/api/training", payload)
                assert status == 400 and json.loads(raw)["error"]["code"] == code
        mirror.index.assert_not_called()
        mirror.fetch.assert_not_called()
        assert not (head.root / "books.sqlite3").exists()
        assert service.status()["storage_gib"] == 2
        for invalid in [True, "4", 4.0, -1, 16]:
            assert _request(server.server_port, "/api/training", dict(consent, storage_gib=invalid))[0] == 400
        assert service.status()["storage_gib"] == 2
        status, _, raw = _request(server.server_port, "/api/training", dict(consent, storage_gib=4))
        assert status == 202
        assert _request(server.server_port, "/api/training", dict(consent, storage_gib=8))[0] == 409
        assert service.status()["storage_gib"] == 4
        waiting = wait_for_phase(service, "reader_wait")
        assert waiting["reader"]["completed"] == waiting["reader"]["discovered"] == 4
        assert waiting["generation"] == 0 and waiting["remaining_seconds"] > 0
        assert _request(server.server_port, "/api/training/stop", {"job_id": json.loads(raw)["id"]})[0] == 202
        assert wait_for_phase(service, "cancelled")["status"] == "cancelled"
        assert _request(server.server_port, "/api/training", {"confirm_train": True, "confirm_internet": True})[0] == 400
    assert sorted(c.kwargs["reader"].manifest["source_id"] for c in train.call_args_list) == [
        "pg-book-123", "pg-book-124", "pg-book-125", "pg-book-126"]
    assert head.read() == before
    with closing(books.BookDiscovery(lab.head())) as session:
        assert session.completed == session.discovered == 4
        assert session.acquire(lab.cancel, Mock())[0] is None
        assert mirror.fetch.call_count == 4
