"""Internet reading with a synthetic mirror, disposable history and loopback API."""
from dataclasses import replace
import hashlib
from io import BytesIO
import json
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_evolution import lab, local_service
from test_server_streaming import _request
from velveteen import catalog, evolution_exchange, internet_learning, pacing
from velveteen.internet_learning import ReaderRotation
from velveteen.language_data import APPROVED_SOURCES, prepare_approved_source


BOOKS = ("pg-alice-11", "pg-reader-14668", "pg-aesop-21")


class Reply(BytesIO):
    status = 200
    headers = {"Content-Type": "text/plain; charset=utf-8"}


@pytest.fixture
def mirror(tmp_path, monkeypatch):
    # Pin a tiny synthetic edition for each reader. Exercise the real download,
    # preparation and cached split checks without contacting the public mirror.
    editions = {}
    headings = ("", "Contents\nLESSON I.\n", "Contents\nThe Lion And The Mouse\n")
    for key, heading in zip(BOOKS, headings, strict=True):
        body = ("*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n" + heading +
                "The old man walked down the hill to see his little friend.\n\n"
                "A small bird flew over the trees and into the garden.\n\n"
                "When the rain came we went back to the house for tea.\n"
                "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***").encode()
        source = replace(APPROVED_SOURCES[key], expected_bytes=len(body),
                         expected_sha256=hashlib.sha256(body).hexdigest())
        monkeypatch.setitem(APPROVED_SOURCES, key, source)
        raw = tmp_path / f"{key}.txt"
        raw.write_bytes(body)
        manifest = prepare_approved_source(raw, tmp_path / key, key)
        monkeypatch.setitem(catalog.SPLITS, key, manifest["dataset_id"])
        editions[source.download_url] = body

    def respond(request, timeout):
        data = editions[request.full_url]
        return Reply(data if request.get_method() == "GET" else b"")

    opener = SimpleNamespace(open=Mock(side_effect=respond))
    monkeypatch.setattr("urllib.request.build_opener", lambda *handlers: opener)
    return opener


def requests(mirror):
    return [(request.get_method(), request.full_url) for (request,), _ in mirror.open.call_args_list]


def test_cold_rotation_rechecks_once_per_session_and_revalidates_cache(tmp_path, mirror):
    cancel = Event()
    urls = [APPROVED_SOURCES[key].download_url for key in BOOKS]
    session = ReaderRotation(tmp_path)
    for count, key in enumerate(BOOKS):
        book, delay = session.acquire(cancel, lambda progress: None)
        assert delay == 0 and book.manifest["source_id"] == key
        assert session.current["status"] == "downloaded" and session.current["completed"] == count
        session.complete()
    assert requests(mirror) == [("GET", url) for url in urls]

    mirror.open.reset_mock()
    mirror.open.side_effect = OSError("offline")
    session = ReaderRotation(tmp_path)
    for key in BOOKS[:2]:
        book, delay = session.acquire(cancel, lambda progress: None)
        assert delay == 0 and book.manifest["source_id"] == key
        assert session.current["status"] == "cached" and session.current["warning"]
        session.complete()
    assert requests(mirror) == [("HEAD", urls[0])]

    # Restart part way through a cycle. A successful HEAD cannot bless bad bytes.
    (tmp_path / "readers" / BOOKS[2] / "train.txt").write_text("changed")
    mirror.open.reset_mock()
    mirror.open.side_effect = lambda *a, **kw: Reply()
    session = ReaderRotation(tmp_path)
    progress = []
    book, delay = session.acquire(cancel, progress.append)
    assert requests(mirror) == [("HEAD", urls[2])]
    assert [(p["key"], p["status"]) for p in progress] == [
        (BOOKS[2], "checking"), (BOOKS[2], "invalid"), (BOOKS[0], "checking")]
    assert delay == 0 and book.manifest["source_id"] == BOOKS[0]
    assert session.current["completed"] == 5 and session.current["available"] == 1


def test_stop_mid_download_resumes_same_reader_and_range(tmp_path, mirror):
    cancel = Event()
    respond = mirror.open.side_effect

    class InterruptedReply(Reply):
        def read(self, size):
            cancel.set()
            return super().read(20)

    def interrupted(request, timeout):
        with respond(request, timeout) as reply:
            return InterruptedReply(reply.read())

    def resumed(request, timeout):
        assert request.get_header("Range") == "bytes=20-"
        with respond(request, timeout) as reply:
            data = reply.read()
        result = Reply(data[20:])
        result.status = 206
        result.headers = {**result.headers, "Content-Range": f"bytes 20-{len(data)-1}/{len(data)}"}
        return result

    mirror.open.side_effect = interrupted
    with pytest.raises(InterruptedError):
        ReaderRotation(tmp_path).acquire(cancel, lambda progress: None)
    mirror.open.side_effect = resumed
    session = ReaderRotation(tmp_path)
    book, delay = session.acquire(Event(), lambda progress: None)
    assert requests(mirror) == [("GET", APPROVED_SOURCES[BOOKS[0]].download_url)] * 2
    assert delay == 0 and book.manifest["source_id"] == BOOKS[0]
    assert session.current["completed"] == 0


def test_failed_readers_back_off_then_retry_without_advancing(tmp_path, monkeypatch):
    now = 100
    monkeypatch.setattr(internet_learning, "time", SimpleNamespace(monotonic=lambda: now))
    acquire = Mock(side_effect=OSError("unavailable"))
    monkeypatch.setattr(catalog, "acquire_reader", acquire)
    session, cancel = ReaderRotation(tmp_path), Event()
    progress = []
    for wait in (10, 20, 40, 80, 160, 300, 300):
        assert session.acquire(cancel, progress.append) == (None, wait)
        now += wait - 1
        assert session.acquire(cancel, progress.append) == (None, 1)
        assert [call.args[1] for call in acquire.call_args_list] == list(BOOKS)
        acquire.reset_mock()
        now += 1
    assert all(p["completed"] == p["available"] == 0 for p in progress)
    acquire.side_effect = None
    assert session.acquire(cancel, progress.append) == (acquire.return_value, 0)
    assert session.current["key"] == BOOKS[0] and session.current["available"] == 1
    assert catalog.RESOURCES[BOOKS[0]]["title"] not in session.current["warning"]


def wait_for_phase(service, phase):
    deadline = time.monotonic() + 5
    while True:
        job = service.status()["job"]
        if job["phase"] == phase:
            return job
        assert job["status"] != "failed" and time.monotonic() < deadline, job
        time.sleep(.01)


@pytest.mark.parametrize("stop_during_upload", [False, True])
def test_next_book_follows_publication_without_overlap_or_rest(lab, monkeypatch, stop_during_upload):
    head = lab.head()
    pacer = pacing.AdaptivePacer(sample=pacing.ResourceSample)
    monkeypatch.setattr(pacing, "AdaptivePacer", lambda: pacer)
    monkeypatch.setattr(head, "space_available", lambda: True)
    monkeypatch.setattr(catalog, "acquire_reader", lambda cache, key, *_: key)
    uploading, finish = Event(), Event()
    order = []

    def train(steps, threads, cancel, *, reader):
        order.append(reader)
        if reader == BOOKS[0]:
            return {"generation": 1}
        cancel.set()  # Observe entry into the next lesson without saving another result.
        raise InterruptedError

    def publish(*args):
        uploading.set()
        assert finish.wait(5)
        order.append("published")
        return {"contribution_id": "sha256:" + "1" * 64}

    monkeypatch.setattr(head, "train", train)
    monkeypatch.setattr(evolution_exchange, "publish", publish)
    monkeypatch.setattr(evolution_exchange.Exchange, "receive", lambda *_: order.append("checked peers"))
    with local_service(head) as (server, service):
        service.internet_education = True
        service.token_file = lab.root / "fixture"
        monkeypatch.setattr(service, "_client", Mock(return_value=Mock()))
        monkeypatch.setattr(service, "_managed_peer_status", lambda: {"status": "connected"})
        status, _, raw = _request(server.server_port, "/api/training", dict(confirm_internet=True, confirm_share=True))
        assert status == 202
        try:
            assert uploading.wait(5), service.status()
            sharing = service.status()["job"]
            assert sharing["phase"] == "sharing" and sharing["rounds_shared"] == 0
            assert order == [BOOKS[0]] and sharing["reader"]["completed"] == 1
            wait = Mock(side_effect=AssertionError("unexpected wait between two available readers"))
            monkeypatch.setattr(service._cancel_training, "wait", wait)
            if stop_during_upload:
                assert _request(server.server_port, "/api/training/stop", {"job_id": json.loads(raw)["id"]})[0] == 202
        finally:
            finish.set()
        final = wait_for_phase(service, "cancelled")
        wait.assert_not_called()
        assert final["rounds_shared"] == 1
        if stop_during_upload:
            assert order[:2] == [BOOKS[0], "published"] and BOOKS[1] not in order
        else:
            assert order == [BOOKS[0], "published", "checked peers", BOOKS[1]]
            assert final["rounds_completed"] == 1 and final["last_round"]
        service._client.return_value.close.assert_called_once()


def test_api_requires_internet_consent_and_stops_wait_without_sample_fallback(lab, monkeypatch):
    head = lab.head()
    before = head.read()
    acquire = Mock(side_effect=[OSError("offline"), ValueError("bad split"), OSError("offline")])
    monkeypatch.setattr(catalog, "acquire_reader", acquire)
    train = Mock(side_effect=AssertionError("no verified reader available"))
    monkeypatch.setattr(head, "train", train)
    pacer = pacing.AdaptivePacer(sample=pacing.ResourceSample)
    monkeypatch.setattr(pacing, "AdaptivePacer", lambda: pacer)
    monkeypatch.setattr(head, "space_available", lambda: True)
    with local_service(head) as (server, service):
        service.internet_education = True
        assert service.status()["internet_education"] and not service.status()["sharing"]
        for payload, code in (({"confirm_train": True}, "internet_not_confirmed"),
                              ({"confirm_train": True, "confirm_internet": 1}, "internet_not_confirmed"),
                              ({"confirm_internet": True}, "training_not_confirmed")):
            status, _, raw = _request(server.server_port, "/api/training", payload)
            assert status == 400 and json.loads(raw)["error"]["code"] == code
        assert service.status()["job"]["status"] == "idle"
        acquire.assert_not_called()
        status, _, raw = _request(server.server_port, "/api/training",
                                  {"confirm_train": True, "confirm_internet": True})
        assert status == 202
        job_id = json.loads(raw)["id"]
        waiting = wait_for_phase(service, "reader_wait")
        assert waiting["reader"]["available"] == 0 and 0 < waiting["remaining_seconds"] <= 10
        assert _request(server.server_port, "/api/training/stop", {"job_id": job_id})[0] == 202
        stopped = wait_for_phase(service, "cancelled")
        assert stopped["status"] == "cancelled" and "remaining_seconds" not in stopped
    assert [call.args[1] for call in acquire.call_args_list] == list(BOOKS)
    train.assert_not_called()
    assert head.read() == before
