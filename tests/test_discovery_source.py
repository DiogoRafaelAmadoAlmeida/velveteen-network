"""Desktop discovery checks use synthetic metadata, text and HTTP responses."""
import gzip
import hashlib
import http.client
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock
import urllib.error

import pytest

from velveteen import catalog, language_data as source
from velveteen.dataset import load_prepared_dataset


ROOT = "https://gutenberg.pglaf.org/cache/epub/"
BOOK = b"""The Project Gutenberg eBook of A Small Journey

Title: A Small Journey
Author: Jane Norton
Release date: June 25, 2008 [eBook #123]
Language: English

*** START OF THE PROJECT GUTENBERG EBOOK A SMALL JOURNEY ***

The old man walked down the hill to see his little friend.

A small bird flew over the trees and into the garden.

When the rain came we went back to the house for tea.

The old man walked down the hill to see his little friend.

Send a letter to the author at nobody@example.invalid about the story.

*** END OF THE PROJECT GUTENBERG EBOOK A SMALL JOURNEY ***
License and notices are not part of this book.
"""
RDF = f"""<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
 xmlns:pg="http://www.gutenberg.org/2009/pgterms/" xmlns:d="http://purl.org/dc/terms/">
 <pg:ebook rdf:about="ebooks/123">
  <d:publisher>Project Gutenberg</d:publisher>
  <d:title>A Small Journey</d:title>
  <d:creator><pg:agent>
   <pg:name>Norton, Jane</pg:name><pg:deathdate>1929</pg:deathdate>
   <pg:webpage rdf:resource="https://example.invalid/never-follow"/>
  </pg:agent></d:creator>
  <d:language><rdf:Description><rdf:value>en</rdf:value></rdf:Description></d:language>
  <d:type><rdf:Description><rdf:value>Text</rdf:value></rdf:Description></d:type>
  <d:rights>Public domain in the USA.</d:rights>
  <d:hasFormat><pg:file rdf:about="https://www.gutenberg.org/ebooks/123.txt.utf-8">
   <d:isFormatOf rdf:resource="ebooks/123"/><d:extent>{len(BOOK)}</d:extent>
   <d:format><rdf:Description><rdf:value>text/plain; charset=utf-8</rdf:value></rdf:Description></d:format>
  </pg:file></d:hasFormat>
 </pg:ebook>
</rdf:RDF>""".encode()


class Reply(BytesIO):
    def __init__(self, data, media="application/octet-stream", status=200, **headers):
        super().__init__(data)
        self.headers = {"Content-Type": media, **headers}
        self.status = status


@pytest.fixture
def mirror(monkeypatch):
    opener = SimpleNamespace(open=Mock())
    opener.cancel = Mock(is_set=Mock(return_value=False), wait=Mock(return_value=False))

    def checked_opener(proxy, https, redirect):
        assert proxy.proxies == {}
        assert isinstance(https, source._MirrorHTTPS)
        assert isinstance(redirect, source._ApprovedMirrorRedirect)
        return opener

    monkeypatch.setattr("urllib.request.build_opener", checked_opener)
    return opener


def test_discovery_validates_and_pins_only_the_prepared_edition(tmp_path, mirror):
    previous = source.list_sources()
    mirror.open.side_effect = [Reply(RDF), Reply(BOOK, "text/plain; charset=utf-8")]
    data = source.acquire_discovered(123, tmp_path, mirror.cancel)
    assert data == load_prepared_dataset(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["manifest.json", "train.txt", "validation.txt"]
    manifest = data.manifest
    assert manifest["source"] == "A Small Journey" and manifest["author"] == "Norton, Jane"
    assert manifest["license"] == source.DISCOVERY_LICENSE and "USA" in manifest["license"]
    assert manifest["source_id"] == "pg-book-123" and manifest["raw_bytes"] == len(BOOK)
    assert manifest["raw_sha256"] == hashlib.sha256(BOOK).hexdigest()
    assert manifest["metadata_sha256"] == hashlib.sha256(RDF).hexdigest()
    assert manifest["exact_duplicates_removed"] == 1
    assert manifest["documents_filtered"] == {"possible_personal_contact": 1}
    passages = data.train_documents + data.validation_documents
    assert len(passages) == 3 and not any("Gutenberg" in p or "notices" in p for p in passages)
    assert [call.args[0].full_url for call in mirror.open.call_args_list] == [
        ROOT + "123/pg123.rdf", ROOT + "123/pg123.txt"]
    mirror.cancel.wait.assert_any_call(2)
    assert previous == source.list_sources() and "pg-book-123" not in catalog.SPLITS


@pytest.mark.parametrize("number", [11, 21, 55, 14668, 0, -1, True, 1_000_000, "12", "../12", "https://example.test"])
def test_discovery_excludes_originals_and_arbitrary_inputs(number, tmp_path, mirror):
    with pytest.raises(ValueError):
        source.acquire_discovered(number, tmp_path, mirror.cancel)
    mirror.open.assert_not_called()


@pytest.mark.parametrize("old,new", [
    (b'about="ebooks/123"', b'about="ebooks/55"'),
    (b"Public domain in the USA.", b"Copyrighted."),
    (b"</d:rights>", b"</d:rights><d:rights>Copyrighted.</d:rights>"),
    (b"Project Gutenberg", b"Another publisher"),
    (b">en<", b">pt<"), (b">Text<", b">Sound<"),
    (b"1929", b"1930"), (b"1929", b""), (b"</d:creator>", b"</d:creator><pg:agent/>"),
    (b"A Small Journey", b"The Wonderful Wizard of Oz"), (b"Norton, Jane", b"Baum, L. Frank"),
    (b"A Small Journey", b"Alice's Adventures in Wonderland"),
    (b"A Small Journey", b"X" * 161), (b"Norton, Jane", b"Y" * 241),
    (b"A Small Journey", b"Title&#x202e;spoof"),
    (b"www.gutenberg.org", b"localhost"), (b"123.txt.utf-8", b"55.txt.utf-8"),
    (b"text/plain", b"text/html"), (str(len(BOOK)).encode(), b"524289"),
    (b"<rdf:RDF", b'<!DOCTYPE rdf:RDF [<!ENTITY x SYSTEM "file:///example">]><rdf:RDF'),
    (b"</rdf:RDF>", b""), (b"</rdf:RDF>", b"\x00</rdf:RDF>"),
])
def test_bad_metadata_never_downloads_the_book(old, new, tmp_path, mirror):
    assert old in RDF
    mirror.open.return_value = Reply(RDF.replace(old, new))
    with pytest.raises(ValueError):
        source.acquire_discovered(123, tmp_path, mirror.cancel)
    assert mirror.open.call_count == 1 and not list(tmp_path.iterdir())


@pytest.mark.parametrize("body", [
    BOOK[:-1], BOOK + b"x", BOOK.replace(b"123", b"124"), BOOK.replace(b"English", b"Spanish"),
    BOOK.replace(b"Journey", b"Journal"), BOOK.replace(b"END OF", b"XYZ OF"),
    BOOK.replace(b"rain", b"\xffain"), BOOK.replace(b"rain", b"\x00ain"),
])
def test_edition_must_match_size_identity_language_title_and_markers(body, tmp_path, mirror):
    mirror.open.side_effect = [Reply(RDF), Reply(body, "text/plain")]
    with pytest.raises(ValueError):
        source.acquire_discovered(123, tmp_path, mirror.cancel)
    assert not list(tmp_path.iterdir())


def test_stop_before_and_between_requests_and_during_rate_limit(tmp_path, mirror):
    mirror.cancel.is_set.return_value = True
    with pytest.raises(InterruptedError):
        source.acquire_discovered(123, tmp_path, mirror.cancel)
    mirror.open.assert_not_called()
    mirror.cancel.is_set.return_value = False
    mirror.cancel.wait.side_effect = lambda seconds: seconds == 2
    mirror.open.return_value = Reply(RDF)
    with pytest.raises(InterruptedError):
        source.acquire_discovered(123, tmp_path, mirror.cancel)
    assert mirror.open.call_count == 1
    mirror.cancel.wait.side_effect = lambda seconds: seconds > 0
    mirror.open.return_value = Reply(RDF)
    with pytest.raises(InterruptedError):
        source.acquire_discovered(123, tmp_path, mirror.cancel, rate=1)
    assert mirror.cancel.wait.call_args.args[0] > 100 and not list(tmp_path.iterdir())


def test_checked_index_download_is_fixed_and_bounded(mirror):
    compressed = gzip.compress(b"synthetic weekly catalog")
    mirror.open.return_value = Reply(compressed, **{"Content-Length": str(len(compressed))})
    assert source.download_book_index(mirror.cancel) == compressed
    request = mirror.open.call_args.args[0]
    assert request.full_url == ROOT + "feeds/pg_catalog.csv.gz" and request.get_method() == "GET"
    for response in (Reply(b"not gzip"), Reply(compressed, "text/html"), Reply(compressed, status=302),
                     Reply(compressed, status=206), Reply(compressed, **{"Content-Encoding": "gzip"}),
                     Reply(compressed, **{"Content-Length": str(12 * 1024**2 + 1)})):
        mirror.open.return_value = response
        with pytest.raises(ValueError):
            source.download_book_index(mirror.cancel)


def test_size_without_length_and_missing_vs_retryable_book_errors(tmp_path, mirror):
    mirror.open.return_value = Reply(b"X" * (64 * 1024 + 1))
    with pytest.raises(ValueError, match="limit"):
        source.acquire_discovered(123, tmp_path, mirror.cancel)
    mirror.open.return_value = Reply(RDF, **{"Content-Length": str(len(RDF) + 1)})
    with pytest.raises(OSError, match="incomplete"):
        source.acquire_discovered(123, tmp_path, mirror.cancel)
    for status, expected in ((404, ValueError), (410, ValueError), (429, OSError), (503, OSError)):
        mirror.open.side_effect = urllib.error.HTTPError(ROOT, status, "", {}, BytesIO())
        with pytest.raises(expected):
            source.acquire_discovered(123, tmp_path, mirror.cancel)
    mirror.open.side_effect = http.client.IncompleteRead(b"partial")
    with pytest.raises(OSError, match="interrupted"):
        source.acquire_discovered(123, tmp_path, mirror.cancel)
