from __future__ import annotations

import hashlib
import io

import pytest

from velveteen.dataset import load_prepared_dataset
from velveteen.language_data import (
    APPROVED_SOURCES,
    ApprovedSource,
    _deduplicate,
    detect_language,
    download_source,
    extract_book_body,
    prepare_approved_source,
    prepare_streaming_text_file,
)


def test_source_catalog_pins_reviewed_mirror_and_provenance():
    source = APPROVED_SOURCES["pg-alice-11"]
    assert source.download_url == source.source_url
    assert source.download_url.startswith("https://gutenberg.pglaf.org/")
    assert len(source.expected_sha256) == 64
    assert "life-plus-70" in source.review_note


def test_download_resumes_partial_file_and_verifies_digest(tmp_path, monkeypatch):
    payload = b"A small plain-text book from a test mirror."
    source = ApprovedSource(
        source_id="test-source", title="Test", author="Test", author_dates="1800-1880",
        first_publication_year=1850, language="en", ebook_id=123,
        source_url="https://gutenberg.pglaf.org/cache/epub/123/pg123.txt",
        landing_page="https://www.gutenberg.org/ebooks/123", license="test license",
        license_url="https://example.test/license", expected_sha256=hashlib.sha256(payload).hexdigest(),
        expected_bytes=len(payload), maximum_bytes=1000,
    )
    monkeypatch.setitem(APPROVED_SOURCES, "test-source", source)
    target = tmp_path / "source.txt"
    partial = target.with_name(target.name + ".test-source.part")
    partial.write_bytes(payload[:10])
    requested_headers = {}

    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Type": "text/plain", "Content-Range": f"bytes 10-{len(payload)-1}/{len(payload)}"}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.close()

    class Opener:
        def open(self, request, timeout):
            requested_headers.update(request.header_items())
            assert timeout == 60
            return Response(payload[10:])

    monkeypatch.setattr("urllib.request.build_opener", lambda *_handlers: Opener())
    result = download_source("test-source", target)
    assert result["status"] == "downloaded"
    assert target.read_bytes() == payload
    assert "Range" in requested_headers
    assert requested_headers["Range"] == "bytes=10-"
    assert not partial.exists()


def test_reviewed_mirror_metadata_requires_both_exact_digests(tmp_path, monkeypatch):
    from dataclasses import replace
    from velveteen.language_data import _MIRROR_REVISIONS

    key = "pg-wizard-55"
    original = b"Header\r\nA small sample book.\r\n"
    revised = original.replace(b"A small", b"Isbn (html): 979-8-238-00055-8\r\n\r\nA small")
    source = replace(APPROVED_SOURCES[key], expected_bytes=len(original),
                     expected_sha256=hashlib.sha256(original).hexdigest())
    monkeypatch.setitem(APPROVED_SOURCES, key, source)
    pin = (len(revised), hashlib.sha256(revised).hexdigest())
    monkeypatch.setitem(_MIRROR_REVISIONS, key, pin)
    target = tmp_path / "book"
    partial = target.with_name(target.name + f".{key}.part")

    class Reply(io.BytesIO):
        headers = {"Content-Type": "text/plain"}
        status = 200

    class Opener:
        def open(self, request, timeout):
            return reply

    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    reply = Reply(revised)
    with pytest.raises(ValueError, match="download limit"):
        download_source(key, target, max_bytes=len(revised) - 1)
    assert not target.exists()
    # Even a change erased by metadata normalization must fail the wire pin.
    reply = Reply(revised.replace(b"00055", b"00056"))
    with pytest.raises(ValueError, match="digest"):
        download_source(key, target)
    assert not target.exists()
    changed = revised.replace(b"book", b"text")
    monkeypatch.setitem(_MIRROR_REVISIONS, key, (len(changed), hashlib.sha256(changed).hexdigest()))
    reply = Reply(changed)
    with pytest.raises(ValueError, match="reviewed source digest"):
        download_source(key, target)
    assert not target.exists()
    monkeypatch.setitem(_MIRROR_REVISIONS, key, pin)
    offset = len(revised) - 5
    partial.write_bytes(revised[:offset])
    reply = Reply(revised[offset:])
    reply.status = 206
    reply.headers["Content-Range"] = f"bytes {offset}-{len(revised)-1}/{len(revised)}"
    result = download_source(key, target)
    assert (result["mirror_bytes"], result["mirror_sha256"]) == pin
    assert result["sha256"] == source.expected_sha256 and target.read_bytes() == original
    assert download_source(key, target)["status"] == "already_verified"


def test_extraction_language_detection_and_exact_deduplication():
    text = "Header\n*** START OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\n\nThe rabbit walks slowly through the garden and looks at the flowers.\n\n"
    text += "Alice reads a little book and asks the rabbit where he is going.\n\n*** END OF THE PROJECT GUTENBERG EBOOK SAMPLE ***\nFooter"
    body = extract_book_body(text)
    assert "Header" not in body and "Footer" not in body
    assert detect_language(body)[0] == "en"
    assert detect_language("A menina encontrou o caminho e voltou para casa com a mãe.")[0] == "pt"
    text_a = "A curious rabbit watches the children play beside the small garden gate."
    text_b = "A curious rabbit watches the children play beside the small garden gate."
    unique, exact_removed, near_removed = _deduplicate([text_a, text_b])
    assert unique == [text_a]
    assert exact_removed == 1
    assert near_removed == 0


def test_prepare_approved_source_filters_quality_and_emits_verifiable_manifest(tmp_path, monkeypatch):
    body = "\n\n".join([
        "The curious rabbit walked slowly beside the garden while the children watched quietly.",
        "Alice opened the book and read a story about a little bird that flew across the green field.",
        "The children wondered whether the rabbit could hear them from behind the old wooden gate.",
        "The garden was full of bright flowers and the path continued beside a little stream.",
        "The small bird returned to the tree after the rain stopped and the sunlight came back.",
        "The rabbit listened carefully and then answered the children with a gentle movement of his head.",
        "A contact note says that readers can send questions to contact@example.invalid after reading the story.",
    ])
    raw_bytes = ("*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n" + body +
                "\n*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n").encode()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    source = ApprovedSource(
        source_id="test-source", title="Test", author="Test", author_dates="1800-1880",
        first_publication_year=1850, language="en", ebook_id=123,
        source_url="https://gutenberg.pglaf.org/cache/epub/123/pg123.txt",
        landing_page="https://www.gutenberg.org/ebooks/123", license="test license",
        license_url="https://example.test/license", expected_sha256=digest, expected_bytes=len(raw_bytes),
    )
    monkeypatch.setitem(APPROVED_SOURCES, "test-source", source)
    raw = tmp_path / "raw.txt"
    raw.write_bytes(raw_bytes)
    output = tmp_path / "prepared"
    manifest = prepare_approved_source(raw, output, "test-source", split_seed=3)
    prepared = load_prepared_dataset(output)
    assert manifest["schema_version"] == 2
    assert manifest["dataset_kind"] == "language-pretraining"
    assert manifest["documents_filtered"].get("possible_personal_contact", 0) == 1
    assert prepared.train_documents
    assert prepared.validation_documents

    raw.write_bytes(raw_bytes + b"tampered")
    with pytest.raises(ValueError, match="reviewed checksum"):
        prepare_approved_source(raw, tmp_path / "another", "test-source")


def test_streaming_preparation_uses_disk_backed_dedup_and_reproducible_splits(tmp_path):
    paragraphs = [
        "The curious rabbit walked slowly beside the garden while the children watched quietly.",
        "Alice opened the book and read a story about a little bird that flew across the green field.",
        "The children wondered whether the rabbit could hear them from behind the old wooden gate.",
        "The garden was full of bright flowers and the path continued beside a little stream.",
        "The small bird returned to the tree after the rain stopped and the sunlight came back.",
        "The curious rabbit walked slowly beside the garden while the children watched quietly.",
        "A contact note says that readers can send questions to contact@example.invalid after reading the story.",
    ]
    raw = tmp_path / "corpus.txt"
    raw.write_text("\n\n".join(paragraphs) + "\n\n" + "x" * 200_010 + "\n\n", encoding="utf-8")
    first = prepare_streaming_text_file(raw, tmp_path / "prepared-a", source="curated test corpus", license_name="MIT")
    second = prepare_streaming_text_file(raw, tmp_path / "prepared-b", source="curated test corpus", license_name="MIT")
    prepared = load_prepared_dataset(tmp_path / "prepared-a")
    assert first["dataset_id"] == second["dataset_id"]
    assert first["exact_duplicates_removed"] == 1
    assert first["documents_filtered"].get("possible_personal_contact") == 1
    assert first["documents_filtered"].get("document_exceeds_200000_characters") == 1
    assert prepared.train_documents
    assert prepared.validation_documents
    with pytest.raises(ValueError, match="maximum byte size"):
        prepare_streaming_text_file(raw, tmp_path / "too-small-limit", source="test", license_name="MIT", max_bytes=10)


def test_mirror_rejects_redirects_internal_addresses_and_unsafe_responses(monkeypatch, tmp_path):
    import socket
    from velveteen.language_data import _PublicMirror, _ApprovedMirrorRedirect, MIRROR_HOST
    with pytest.raises(ValueError, match="redirect"):
        _ApprovedMirrorRedirect().redirect_request(None, None, 301, None, {}, f"https://{MIRROR_HOST}/else")
    for address in ("127.0.0.1", "10.0.0.1", "169.254.169.254", "::ffff:192.168.1.1", "::1", "ff02::1"):
        monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", (address, 443))])
        with pytest.raises(ValueError, match="non-public"):
            _PublicMirror(MIRROR_HOST).connect()

    class Reply(io.BytesIO):
        status = 200

    class Opener:
        def open(self, request, timeout):
            return Reply(b"corrupt")

    monkeypatch.setattr("urllib.request.build_opener", lambda *args: Opener())
    for headers in ({"Content-Type": "application/octet-stream"},
                    {"Content-Type": "text/plain", "Content-Encoding": "gzip"}, {}):
        Reply.headers = headers
        with pytest.raises(ValueError, match="encoding"):
            download_source("pg-reader-14668", tmp_path/"book")
    Reply.headers = {"Content-Type": "text/plain"}
    with pytest.raises(ValueError, match="digest"):
        download_source("pg-reader-14668", tmp_path/"book")
    assert not (tmp_path/"book").exists()


def test_reader_cache_rejects_wrong_split_quota_and_holdout(tmp_path):
    from threading import Event
    from velveteen.catalog import acquire_reader, SPLITS
    cancel = Event()
    for key in ("pg-wizard-55", "https://example.test/"):
        with pytest.raises(ValueError, match="unapproved"):
            acquire_reader(tmp_path, key, 524288, cancel, 0)
    for key in SPLITS:
        with pytest.raises(ValueError, match="quota"):
            acquire_reader(tmp_path, key, 524288, cancel, 0, quota=512)
    cancel.set()
    with pytest.raises(InterruptedError):
        acquire_reader(tmp_path, "pg-reader-14668", 524288, cancel, 0)
