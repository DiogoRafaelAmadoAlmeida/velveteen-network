"""Bounded acquisition and preparation from the approved educational mirror.

Reviewed editions stay pinned for existing protocols. Desktop discovery uses
separate metadata and text checks. Only prepared splits are retained for these
new editions, with hashes for both inputs and the filtered output.
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import socket
import json
import os
import re
import sqlite3
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .dataset import PreparedDataset, canonical_json, clean_document, load_prepared_dataset, sha256_bytes


MIRROR_HOST = "gutenberg.pglaf.org"
SCHEMA_VERSION = 2
MAX_DOWNLOAD_BYTES = 16 * 1024 * 1024
MAX_DOCUMENTS = 2_000_000


@dataclass(frozen=True)
class ApprovedSource:
    source_id: str
    title: str
    author: str
    author_dates: str
    first_publication_year: int
    language: str
    ebook_id: int
    source_url: str
    landing_page: str
    license: str
    license_url: str
    expected_sha256: str
    expected_bytes: int
    maximum_bytes: int = MAX_DOWNLOAD_BYTES
    review_note: str = ""

    @property
    def download_url(self) -> str:
        return f"https://{MIRROR_HOST}/cache/epub/{self.ebook_id}/pg{self.ebook_id}.txt"


APPROVED_SOURCES: dict[str, ApprovedSource] = {
    "pg-alice-11": ApprovedSource(
        source_id="pg-alice-11",
        title="Alice's Adventures in Wonderland",
        author="Lewis Carroll",
        author_dates="1832-1898",
        first_publication_year=1865,
        language="en",
        ebook_id=11,
        source_url="https://gutenberg.pglaf.org/cache/epub/11/pg11.txt",
        landing_page="https://www.gutenberg.org/ebooks/11",
        license="Public-domain literary text after removal of Project Gutenberg header and trademark material; verify local jurisdiction before reuse.",
        license_url="https://www.gutenberg.org/policy/license.html",
        expected_sha256="01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e",
        expected_bytes=174311,
        review_note="The catalog records the 1865 publication, author dates, English language and U.S. public-domain status. The author's 1898 death also places the original text beyond the EU life-plus-70 term. The training pipeline strips the Project Gutenberg header and footer. The raw eBook is not redistributed.",
    ),
    "pg-wizard-55": ApprovedSource(
        source_id="pg-wizard-55",
        title="The Wonderful Wizard of Oz",
        author="L. Frank Baum",
        author_dates="1856-1919",
        first_publication_year=1900,
        language="en",
        ebook_id=55,
        source_url="https://gutenberg.pglaf.org/cache/epub/55/pg55.txt",
        landing_page="https://www.gutenberg.org/ebooks/55",
        license="Public-domain literary text after removal of Project Gutenberg header and trademark material; verify local jurisdiction before reuse.",
        license_url="https://www.gutenberg.org/policy/license.html",
        expected_sha256="969bffab7740d4d8a0bac332d78bd0152ad4a40a2efc52f06c74a9bb6120be75",
        expected_bytes=237232,
        review_note="The catalog records the 1900 publication, author dates, English language and U.S. public-domain status. The author's 1919 death also places the original text beyond the EU life-plus-70 term. This source is reserved for independent holdout evaluation in the initial experiment.",
    ),
}


def _reader(name, title, author, dates, year, number, checksum, size):
    url = f"https://{MIRROR_HOST}/cache/epub/{number}/pg{number}.txt"
    APPROVED_SOURCES[name] = ApprovedSource(
        name, title, author, dates, year, "en", number, url, f"https://www.gutenberg.org/ebooks/{number}",
        "Public-domain text in the USA. Check local rights before use. No redistribution of the raw eBook.",
        "https://www.gutenberg.org/policy/license.html", checksum, size,
        review_note="Project Gutenberg marks the text public domain in the USA. Original author or translator "
                    "died before 1901. Exclude transcriber notes, front matter and branded notices.")


_reader("pg-aesop-21", "Three hundred Aesop’s fables", "Aesop, translated by George Fyler Townsend",
        "Townsend 1814-1900", 1867, 21, "48f2d310226e175250988747ba4c81ff832a218b83c141b38c6dc047a25c1958", 272338)
_reader("pg-reader-14668", "McGuffey’s Second Eclectic Reader", "William Holmes McGuffey",
        "1800-1873", 1879, 14668, "5c9899998fe58ed92b31b59b2d05c0a532a6234a30f0dedbf3e08c86b4e9556f", 121639)


class _PublicMirror(http.client.HTTPSConnection):
    def connect(self):
        # Connect to the checked numeric address, keeping the original name for TLS/SNI.
        if self.host != MIRROR_HOST or self.port != 443 or self._tunnel_host:
            raise ValueError("unexpected mirror destination")
        addresses = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        failure = None
        for family, kind, proto, _, address in addresses[:8]:
            ip = ipaddress.ip_address(address[0])
            ip = getattr(ip, "ipv4_mapped", None) or ip
            if not ip.is_global or ip.is_multicast or ip.is_reserved:
                raise ValueError("non-public mirror address")
            raw = socket.socket(family, kind, proto)
            try:
                raw.settimeout(self.timeout)
                raw.connect(address)
                self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
                return
            except OSError as exc:
                raw.close()
                failure = exc
        raise failure or OSError("no reachable mirror addresses")


class _MirrorHTTPS(urllib.request.HTTPSHandler):
    def https_open(self, request):
        return self.do_open(_PublicMirror, request, context=self._context)


class _ApprovedMirrorRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("educational downloads forbid redirects")


# The historical APPROVED_SOURCES catalog stays immutable during desktop discovery.
DISCOVERY_LIMIT = 512 * 1024
DISCOVERY_LICENSE = "Public domain in the USA. Check local rights before use. No redistribution of the raw eBook."
_INDEX_PATH = "/cache/epub/feeds/pg_catalog.csv.gz"
_RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
_NAMESPACES = {"rdf": _RDF[1:-1], "pg": "http://www.gutenberg.org/2009/pgterms/",
               "dc": "http://purl.org/dc/terms/"}


def discovery_id(key: str) -> int:
    """Only fresh numeric Gutenberg IDs can become desktop book keys."""
    match = re.fullmatch(r"pg-book-([1-9][0-9]{0,5})", key) if isinstance(key, str) else None
    if not match or int(match[1]) in {11, 21, 55, 14668}:
        raise ValueError("invalid or reserved Gutenberg ID")
    return int(match[1])


def discovery_url(ebook_id: int) -> str:
    if type(ebook_id) is not int or not 1 <= ebook_id <= 999999:
        raise ValueError("invalid Gutenberg ID")
    discovery_id(f"pg-book-{ebook_id}")
    return f"https://{MIRROR_HOST}/cache/epub/{ebook_id}/pg{ebook_id}.txt"


def reserved_book(title: str, author: str) -> bool:
    """Keep other editions of the holdout and starter books out of discovery."""
    words = " ".join(re.findall(r"[^\W_]+", title.casefold()))
    return bool(re.search(r"\bbaum\b", author, re.I) or "wizard of oz" in words
                or ("alice" in words and "wonderland" in words)
                or ("mcguffey" in words and "second" in words)
                or ("aesop" in words and "fables" in words))


def _mirror_bytes(url, media_types, limit, cancel, rate):
    """Read one bounded, unencoded response. Only callers here construct URLs."""
    if cancel.is_set():
        raise InterruptedError
    request = urllib.request.Request(url, headers={
        "User-Agent": "VelveteenNetworkDatasetPrep/0.1", "Accept": ", ".join(media_types),
    })
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _MirrorHTTPS(), _ApprovedMirrorRedirect())
    try:
        with opener.open(request, timeout=10) as response:
            media = response.headers.get("Content-Type", "").partition(";")[0].strip().lower()
            length = response.headers.get("Content-Length")
            if (response.status != 200 or media not in media_types
                    or response.headers.get("Content-Encoding", "identity").lower() != "identity"
                    or length is not None and (not re.fullmatch("[0-9]{1,9}", length) or not 0 < int(length) <= limit)):
                raise ValueError("unexpected mirror response, size or encoding")
            payload = bytearray()
            started = time.monotonic()
            while True:
                if cancel.is_set():
                    raise InterruptedError
                block = response.read(min(64 * 1024, limit + 1 - len(payload)))
                if not block:
                    break
                payload.extend(block)
                if len(payload) > limit:
                    raise ValueError("mirror response exceeds the download limit")
                if rate and cancel.wait(max(0, len(payload) / rate - (time.monotonic() - started))):
                    raise InterruptedError
            if length is not None and int(length) != len(payload):
                raise OSError("incomplete mirror transfer")
            return bytes(payload)
    except urllib.error.HTTPError as error:
        error.close()
        if error.code in {404, 410}:
            raise ValueError("book or metadata unavailable") from error
        raise
    except http.client.HTTPException as error:
        raise OSError("interrupted mirror transfer") from error


def download_book_index(cancel, rate=262144) -> bytes:
    """The fixed weekly catalog is only a source of candidate IDs."""
    payload = _mirror_bytes(f"https://{MIRROR_HOST}{_INDEX_PATH}",
                            ("application/octet-stream", "application/gzip"),
                            12 * 1024 * 1024, cancel, rate)
    if not payload.startswith(b"\x1f\x8b\x08"):
        raise ValueError("invalid compressed book index")
    return payload


def _one(parent, path):
    fields = parent.findall(path, _NAMESPACES)
    if len(fields) != 1:
        raise ValueError("missing or ambiguous book metadata")
    return fields[0]


def _field(parent, path):
    field = _one(parent, path)
    if len(field) or not field.text:
        raise ValueError("invalid metadata value")
    return field.text.strip()


def _book_metadata(raw: bytes, ebook_id: int):
    # Decode strictly before looking for forbidden markup. No DTDs, entities,
    # external resources or alternate encodings are needed for a Gutenberg record.
    xml = raw.decode("utf-8-sig")
    if "<!" in xml or "\x00" in xml:
        raise ValueError("unexpected markup in book metadata")
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as error:
        raise ValueError("malformed book metadata") from error
    book = _one(root, "pg:ebook")
    if (root.tag != _RDF + "RDF" or book.get(_RDF + "about") != f"ebooks/{ebook_id}"
            or _field(book, "dc:publisher") != "Project Gutenberg"
            or _field(book, "dc:rights") != "Public domain in the USA."
            or _field(_one(book, "dc:language"), "rdf:Description/rdf:value") != "en"
            or _field(_one(book, "dc:type"), "rdf:Description/rdf:value") != "Text"):
        raise ValueError("book identity, publisher, rights, language or type is ineligible")
    creator = _one(_one(book, "dc:creator"), "pg:agent")
    death = _field(creator, "pg:deathdate")
    author = _field(creator, "pg:name")
    title = " ".join(re.sub(r"\$[a-z]\s+", "", _field(book, "dc:title")).split())
    if (book.findall(".//pg:agent", _NAMESPACES) != [creator]
            or not re.fullmatch("[1-9][0-9]{0,3}", death) or int(death) >= 1930
            or not title.isprintable() or not 0 < len(title.encode()) <= 160
            or not author.isprintable() or not 0 < len(author.encode()) <= 240
            or reserved_book(title, author)):
        raise ValueError("ineligible book title, contributors or author dates")
    # Match the generated UTF-8 edition specifically, never follow RDF links.
    expected = f"https://www.gutenberg.org/ebooks/{ebook_id}.txt.utf-8"
    edition = _one(book, f"dc:hasFormat/pg:file[@rdf:about='{expected}']")
    size = _field(edition, "dc:extent")
    if (_one(edition, "dc:isFormatOf").get(_RDF + "resource") != f"ebooks/{ebook_id}"
            or _field(edition, "dc:format/rdf:Description/rdf:value") != "text/plain; charset=utf-8"
            or not re.fullmatch("[1-9][0-9]{0,5}", size) or int(size) > DISCOVERY_LIMIT):
        raise ValueError("book format or size is ineligible")
    return title, author, death, int(size)


def acquire_discovered(ebook_id: int, output_dir: Path, cancel, rate=262144) -> PreparedDataset:
    """Validate metadata and bytes, then prepare a locally pinned desktop edition."""
    url = discovery_url(ebook_id)
    metadata_url = url.removesuffix(".txt") + ".rdf"
    metadata = _mirror_bytes(metadata_url, ("application/octet-stream", "application/rdf+xml"),
                             64 * 1024, cancel, rate)
    title, author, death, size = _book_metadata(metadata, ebook_id)
    if cancel.wait(2):
        raise InterruptedError
    raw = _mirror_bytes(url, ("text/plain",), size, cancel, rate)
    if len(raw) != size:
        raise ValueError("book length differs from its metadata")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    start = _START_RE.search(text, 0, 16384)
    if not start or "\x00" in text or _START_RE.search(text, start.end()) or len(_END_RE.findall(text)) != 1:
        raise ValueError("invalid Gutenberg book boundaries")
    header = text[:start.start()]
    titles = re.findall(r"^Title:[ \t]*(.+(?:\n[ \t]+\S.*)*)$", header, re.M)
    if (re.findall(r"\[eBook #([0-9]+)\]", header, re.I) != [str(ebook_id)]
            or re.findall(r"^Language:[ \t]*(.+)$", header, re.M) != ["English"]
            or len(titles) != 1 or " ".join(titles[0].split()).casefold() != title.casefold()):
        raise ValueError("book header differs from its metadata")
    provenance = dict(
        source_id=f"pg-book-{ebook_id}", source=title, author=author, author_dates=f"d. {death}",
        source_url=url, landing_page=f"https://www.gutenberg.org/ebooks/{ebook_id}",
        license=DISCOVERY_LICENSE, license_url="https://www.gutenberg.org/policy/license.html",
        license_review="Automated Project Gutenberg rights check. One credited author, died before 1930.",
        language="en", metadata_url=metadata_url, metadata_sha256=sha256_bytes(metadata),
        raw_sha256=sha256_bytes(raw), raw_bytes=size,
    )
    _prepare_book(extract_book_body(text), output_dir, provenance, cancel=cancel)
    return load_prepared_dataset(output_dir)


def list_sources() -> list[dict[str, Any]]:
    """Return public provenance and license records, without private data."""
    rows = []
    for source in APPROVED_SOURCES.values():
        row = asdict(source)
        row["download_url"] = source.download_url
        row["maximum_bytes"] = source.maximum_bytes
        rows.append(row)
    return rows


def check_source_online(source_id: str, *, timeout: int = 5) -> bool:
    """Check reachability on a warm start without downloading the book again.

    Response headers never authorize a new revision. Cached splits still need
    full local verification, even if the mirror returns a successful response.
    """
    source = APPROVED_SOURCES[source_id]
    if source.source_url != source.download_url:
        raise ValueError("unexpected mirror destination")
    return _check_online(source.download_url, timeout)


def check_book_online(number: int) -> bool:
    """Probe only the pending book when resuming an interrupted round."""
    return _check_online(discovery_url(number), 5)


def _check_online(url, timeout):
    request = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "VelveteenNetworkDatasetPrep/0.1",
                                              "Accept": "text/plain"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _MirrorHTTPS(), _ApprovedMirrorRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            return (response.status == 200 and
                    response.headers.get("Content-Type", "").split(";")[0].strip().lower() == "text/plain")
    except (OSError, ValueError, http.client.HTTPException):
        return False


# The mirror added an ISBN and revised its footer in January 2027. These
# transport pins stay separate from the signed catalog and original raw pins.
_MIRROR_REVISIONS = {
    "pg-alice-11": (174404, "000e2fb0cf1059f6ae6fd45269c4ea1c878f98ba5f4360f7d21abff2dd172b09"),
    "pg-aesop-21": (272431, "5845e8efadec5c4225d1c5b555d03b45ea7be6b7470c2f695c43e927c7b52163"),
    "pg-wizard-55": (237325, "f880b5f5d116dd6974f28baf60ee4981c49c30093caf35ca5f2364917d0e1bfc"),
}


def _original_notices(data: bytes) -> bytes:
    """Reverse only the reviewed metadata edits between two whole-file checks."""
    data = re.sub(rb"Isbn \(html\): 979-8-238-\d{5}-\d\r\n\r\n", b"", data, count=1)
    data = data.replace(
        b"If you enjoyed this eBook, please consider making a donation to Project Gutenberg.\r\n"
        b"For details, please visit www.gutenberg.org/donate/\r\n",
        "Updated editions will replace the previous one—the old editions will\r\nbe renamed.\r\n".encode(), 1)
    data = data.replace(b"visit www.gutenberg.org/donate/.\r\n", b"visit www.gutenberg.org/donate.\r\n", 1)
    return data.replace(b"Project Gutenberg eBooks have often been created from several printed",
                        b"Project Gutenberg eBooks are often created from several printed", 1)


def download_source(source_id: str, output_path: str | Path, timeout: int = 60, *, cancel=None, rate: int = 0,
                    max_bytes: int = MAX_DOWNLOAD_BYTES) -> dict[str, Any]:
    """Download one reviewed text, resuming a partial file and pinning its digest."""
    try:
        source = APPROVED_SOURCES[source_id]
    except KeyError as exc:
        raise ValueError(f"unknown or unapproved dataset source: {source_id}") from exc
    revision = _MIRROR_REVISIONS.get(source_id)
    lengths = {source.expected_bytes}
    if revision:
        lengths.add(revision[0])
    budget = min(source.maximum_bytes, max_bytes, max(lengths))
    if budget < source.expected_bytes:
        raise ValueError("dataset exceeds the configured download limit")
    parsed = urlparse(source.download_url)
    if parsed.scheme != "https" or parsed.netloc != MIRROR_HOST or source.source_url != source.download_url:
        raise ValueError("approved source URL is outside the configured HTTPS mirror")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + f".{source_id}.part")
    if target.exists():
        digest, size = _hash_file(target)
        if digest != source.expected_sha256 or size != source.expected_bytes:
            raise ValueError("existing dataset file does not match the reviewed source digest")
        return {"source_id": source_id, "path": str(target), "sha256": digest, "bytes": size, "status": "already_verified"}

    offset = partial.stat().st_size if partial.exists() else 0
    if offset == source.expected_bytes and _hash_file(partial)[0] == source.expected_sha256:
        partial.replace(target)
        return {"source_id": source_id, "path": str(target), "sha256": source.expected_sha256,
                "bytes": offset, "status": "resumed"}
    if offset >= budget:
        partial.unlink()
        offset = 0
    headers = {"User-Agent": "VelveteenNetworkDatasetPrep/0.1", "Accept": "text/plain"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(source.download_url, headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _MirrorHTTPS(), _ApprovedMirrorRedirect())
    try:
        with opener.open(request, timeout=timeout) as response:
            status = response.status if hasattr(response, "status") else response.getcode()
            resume = offset > 0 and status == 206
            if (status != 200 and not resume
                    or response.headers.get("Content-Type", "").split(";")[0].strip().lower() != "text/plain"
                    or response.headers.get("Content-Encoding", "identity").lower() != "identity"):
                raise ValueError("unexpected mirror response or encoding")
            if resume:
                content_range = response.headers.get("Content-Range", "")
                if content_range not in {f"bytes {offset}-{n - 1}/{n}" for n in lengths if offset < n <= budget}:
                    raise ValueError("mirror returned an invalid Content-Range for the resumed download")
            mode = "ab" if resume else "wb"
            written = offset if resume else 0
            started, initial = time.monotonic(), written
            with partial.open(mode) as stream:
                while True:
                    if cancel and cancel.is_set():
                        raise InterruptedError("download stopped")
                    block = response.read(64 * 1024)
                    if not block:
                        break
                    written += len(block)
                    if written > budget:
                        raise ValueError("dataset exceeded its configured download limit")
                    stream.write(block)
                    while rate and time.monotonic() - started < (written - initial) / rate:
                        if cancel and cancel.is_set():
                            raise InterruptedError("download stopped")
                        time.sleep(0.1)
                stream.flush()
                os.fsync(stream.fileno())
    except BaseException as error:
        # Keep a bounded partial file so a later retry can resume it.
        if partial.exists() and partial.stat().st_size > budget:
            partial.unlink()
        if isinstance(error, http.client.HTTPException):
            raise OSError("interrupted reader transfer") from error
        raise

    digest, size = _hash_file(partial)
    transport = {}
    if (size, digest) == revision:
        transport = {"mirror_bytes": size, "mirror_sha256": digest}
        original = _original_notices(partial.read_bytes())
        if len(original) != source.expected_bytes or sha256_bytes(original) != source.expected_sha256:
            partial.unlink(missing_ok=True)
            raise ValueError("mirror metadata revision does not reproduce the reviewed source digest")
        with partial.open("wb") as stream:
            stream.write(original)
            stream.flush()
            os.fsync(stream.fileno())
        digest, size = _hash_file(partial)
    if size != source.expected_bytes or digest != source.expected_sha256:
        partial.unlink(missing_ok=True)
        raise ValueError("download digest or size differs from the reviewed source record")
    os.replace(partial, target)
    return {"source_id": source_id, "path": str(target), "sha256": digest, "bytes": size,
            "status": "downloaded", **transport}


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
    return digest.hexdigest(), size


_START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", re.I)
_END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\*\*\*", re.I)
_WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?", re.UNICODE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", re.UNICODE)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d(). -]{7,}\d)(?!\w)")
_ENGLISH_MARKERS = frozenset("the be to of and a in that have i it for not on with he as you do at this but his by from they we say her she or an will my one all would there their what so up out if about who get which go me when make can like time no just him know take people into year your good some could them see other than then now look only come its over think also back after use two how our work first well way even new want because these give day most".split())
_PORTUGUESE_MARKERS = frozenset("o a os as de do da dos das em no na nos nas um uma uns umas e é que para por com não se ao aos à às como mais mas foi era está eu tu ele ela nós vocês eles elas seu sua seus suas ser ter fazer dizer muito também já ou só pelo pela entre sobre depois antes quando onde quem porque então isso esse essa este esta".split())


def extract_book_body(text: str) -> str:
    """Remove Project Gutenberg's branded notice and retain the literary body."""
    start = _START_RE.search(text)
    end = _END_RE.search(text)
    if start is None or end is None or end.start() <= start.end():
        raise ValueError("source does not contain a bounded Project Gutenberg book body")
    return text[start.end():end.start()].strip()


def detect_language(text: str) -> tuple[str, float]:
    """A deterministic English/Portuguese lexical filter with an uncertainty band."""
    words = [word.casefold() for word in _WORD_RE.findall(text)]
    if len(words) < 12:
        return "und", 0.0
    english = sum(word in _ENGLISH_MARKERS for word in words) / len(words)
    portuguese = sum(word in _PORTUGUESE_MARKERS for word in words) / len(words)
    if english >= 0.08 and english >= portuguese * 1.25:
        return "en", english
    if portuguese >= 0.08 and portuguese >= english * 1.25:
        return "pt", portuguese
    return "und", max(english, portuguese)


def _quality_reason(document: str, language: str) -> str | None:
    words = _WORD_RE.findall(document)
    if len(document) < 35 or len(words) < 6:
        return "too_short"
    if _EMAIL_RE.search(document) or _PHONE_RE.search(document):
        return "possible_personal_contact"
    letters = sum(char.isalpha() for char in document)
    if letters / max(len(document), 1) < 0.35:
        return "low_letter_ratio"
    if re.search(r"(.)\1{7,}", document):
        return "repeated_character_noise"
    detected, confidence = detect_language(document)
    if detected not in {"und", language} or (detected != "und" and confidence < 0.04):
        return "language_mismatch_or_uncertain"
    return None


def _simhash(document: str) -> int:
    words = [word.casefold() for word in _WORD_RE.findall(document)]
    shingles = [" ".join(words[index:index + 4]) for index in range(max(1, len(words) - 3))]
    if not shingles:
        shingles = words
    scores = [0] * 64
    for shingle in shingles:
        value = int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big")
        for bit in range(64):
            scores[bit] += 1 if value & (1 << bit) else -1
    return sum(1 << bit for bit, score in enumerate(scores) if score >= 0)


def _deduplicate(documents: list[str], hamming_threshold: int = 3) -> tuple[list[str], int, int]:
    unique: list[str] = []
    unique_fingerprints: list[int] = []
    exact_seen: set[str] = set()
    bands: dict[tuple[int, int], list[tuple[int, int]]] = {}
    exact_removed = 0
    near_removed = 0
    for document in documents:
        digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
        if digest in exact_seen:
            exact_removed += 1
            continue
        exact_seen.add(digest)
        fingerprint = _simhash(document)
        candidates: set[int] = set()
        for band in range(8):
            value = (fingerprint >> (band * 8)) & 0xFF
            candidates.update(index for index, _ in bands.get((band, value), ()))
        if any((fingerprint ^ unique_fingerprints[index]).bit_count() <= hamming_threshold for index in candidates):
            near_removed += 1
            continue
        index = len(unique)
        unique.append(document)
        unique_fingerprints.append(fingerprint)
        for band in range(8):
            value = (fingerprint >> (band * 8)) & 0xFF
            bands.setdefault((band, value), []).append((index, fingerprint))
    return unique, exact_removed, near_removed


def prepare_approved_source(
    input_path: str | Path,
    output_dir: str | Path,
    source_id: str,
    *,
    validation_fraction: float = 0.2,
    split_seed: int = 17,
) -> dict[str, Any]:
    """Prepare a verified source into deterministic, filtered text splits."""
    try:
        source = APPROVED_SOURCES[source_id]
    except KeyError as exc:
        raise ValueError(f"unknown or unapproved dataset source: {source_id}") from exc
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    raw_path = Path(input_path)
    raw_hash, raw_size = _hash_file(raw_path)
    if raw_hash != source.expected_sha256 or raw_size != source.expected_bytes:
        raise ValueError("raw source does not match the reviewed checksum and size")
    text = raw_path.read_text(encoding="utf-8-sig")
    body = extract_book_body(text)
    if source_id == "pg-aesop-21":
        body = body.split("\nThe Lion And The Mouse\n", 1)[1].split("\nFOOTNOTES\n", 1)[0]
    elif source_id == "pg-reader-14668":
        body = body.split("\nLESSON I.\n", 1)[1]
        body = re.sub(r"\[.*?\]", "", body, flags=re.DOTALL)
    provenance = dict(
        source_id=source.source_id, source=source.title, author=source.author, author_dates=source.author_dates,
        source_url=source.source_url, landing_page=source.landing_page, license=source.license,
        license_url=source.license_url, license_review=source.review_note, language=source.language,
        raw_sha256=raw_hash, raw_bytes=raw_size,
    )
    return _prepare_book(body, output_dir, provenance, validation_fraction, split_seed)


def _prepare_book(body, output_dir, provenance, validation_fraction=0.2, split_seed=17, *, cancel=None):
    """Use the same deterministic filter and split for reviewed and discovered editions."""
    language = provenance["language"]
    detected_language, confidence = detect_language(body)
    if detected_language != language:
        raise ValueError(f"source language metadata says {language}, detected {detected_language}")

    raw_documents = [clean_document(part) for part in re.split(r"\n\s*\n", body)]
    raw_documents = [document for document in raw_documents if document]
    filtered: dict[str, int] = {}
    accepted: list[str] = []
    for document in raw_documents:
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        reason = _quality_reason(document, language)
        if reason:
            filtered[reason] = filtered.get(reason, 0) + 1
            continue
        accepted.append(document)
        if len(accepted) > MAX_DOCUMENTS:
            raise ValueError("source contains more documents than the configured preparation limit")
    unique, exact_removed, near_removed = _deduplicate(accepted)
    if len(unique) < 2:
        raise ValueError("source needs at least two unique, quality-approved documents")

    import random

    indexes = list(range(len(unique)))
    random.Random(split_seed).shuffle(indexes)
    validation_count = max(1, min(len(unique) - 1, round(len(unique) * validation_fraction)))
    validation_indexes = set(indexes[:validation_count])
    train_documents = [document for index, document in enumerate(unique) if index not in validation_indexes]
    validation_documents = [document for index, document in enumerate(unique) if index in validation_indexes]
    train_text = "\n\n".join(train_documents) + "\n"
    validation_text = "\n\n".join(validation_documents) + "\n"
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "dataset_kind": "language-pretraining",
        **provenance,
        "language_detector": "english-portuguese-stopword-heuristic-v1",
        "language_detection_confidence": confidence,
        "documents_before_filtering": len(raw_documents),
        "documents_filtered": filtered,
        "exact_duplicates_removed": exact_removed,
        "near_duplicates_removed": near_removed,
        "deduplication": {"method": "64-bit-simhash-4gram-hamming", "maximum_hamming_distance": 3},
        "documents_after_filtering": len(unique),
        "train_documents": len(train_documents),
        "validation_documents": len(validation_documents),
        "validation_fraction": validation_fraction,
        "split_seed": split_seed,
        "train_sha256": sha256_bytes(train_text.encode("utf-8")),
        "validation_sha256": sha256_bytes(validation_text.encode("utf-8")),
    }
    manifest["dataset_id"] = "sha256:" + sha256_bytes(canonical_json(manifest))
    if cancel is not None and cancel.is_set():
        raise InterruptedError
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "train.txt").write_text(train_text, encoding="utf-8")
    (target / "validation.txt").write_text(validation_text, encoding="utf-8")
    (target / "manifest.json").write_bytes(canonical_json(manifest) + b"\n")
    return manifest


def prepare_streaming_text_file(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    source: str,
    license_name: str,
    language: str = "en",
    source_url: str = "",
    license_url: str = "",
    validation_fraction: float = 0.1,
    split_seed: int = 17,
    max_bytes: int = 1_073_741_824,
) -> dict[str, Any]:
    """Stream paragraph input through disk-backed exact/near-deduplication."""
    if not source.strip() or not license_name.strip():
        raise ValueError("source and license are required")
    if language not in {"en", "pt"}:
        raise ValueError("language must be 'en' or 'pt'")
    if not 0.0 < validation_fraction < 1.0 or max_bytes < 1:
        raise ValueError("validation_fraction or max_bytes is invalid")
    raw_path = Path(input_path)
    if raw_path.is_symlink() or not raw_path.is_file() or raw_path.stat().st_size > max_bytes:
        raise ValueError("input must be a regular file within the configured maximum byte size")
    target = Path(output_dir)
    if target.exists():
        raise FileExistsError(f"prepared dataset already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    raw_hash, raw_size = _hash_file(raw_path)

    with tempfile.TemporaryDirectory(prefix=f".{target.name}.prepare-", dir=target.parent) as temp_name:
        temporary_root = Path(temp_name)
        database_path = temporary_root / "dedup.sqlite3"
        staged_output = temporary_root / "prepared"
        staged_output.mkdir()
        connection = sqlite3.connect(database_path)
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("CREATE TABLE documents (digest TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, sort_key TEXT NOT NULL, body TEXT NOT NULL)")
        connection.execute("CREATE TABLE bands (band INTEGER NOT NULL, value INTEGER NOT NULL, digest TEXT NOT NULL)")
        connection.execute("CREATE INDEX bands_lookup ON bands (band, value)")
        filtered: dict[str, int] = {}
        documents_seen = exact_removed = near_removed = unique_count = 0
        paragraph: list[str] = []
        paragraph_chars = 0
        skip_long_paragraph = False

        def consider(raw_document: str) -> None:
            nonlocal documents_seen, exact_removed, near_removed, unique_count
            document = clean_document(raw_document)
            if not document:
                return
            documents_seen += 1
            reason = _quality_reason(document, language)
            if reason:
                filtered[reason] = filtered.get(reason, 0) + 1
                return
            digest = hashlib.sha256(document.encode("utf-8")).hexdigest()
            if connection.execute("SELECT 1 FROM documents WHERE digest = ?", (digest,)).fetchone():
                exact_removed += 1
                return
            fingerprint = _simhash(document)
            candidates: set[str] = set()
            for band in range(8):
                byte = (fingerprint >> (band * 8)) & 0xFF
                candidates.update(row[0] for row in connection.execute(
                    "SELECT DISTINCT digest FROM bands WHERE band = ? AND value = ?", (band, byte),
                ))
            near = False
            if candidates:
                placeholders = ",".join("?" for _ in candidates)
                for (other_fingerprint,) in connection.execute(
                    f"SELECT fingerprint FROM documents WHERE digest IN ({placeholders})", tuple(candidates),
                ):
                    if (fingerprint ^ int(other_fingerprint, 16)).bit_count() <= 3:
                        near = True
                        break
            if near:
                near_removed += 1
                return
            if unique_count >= MAX_DOCUMENTS:
                raise ValueError("source contains more documents than the configured preparation limit")
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?)",
                (digest, f"{fingerprint:016x}", hashlib.sha256(f"{split_seed}\0{digest}".encode()).hexdigest(), document),
            )
            connection.executemany(
                "INSERT INTO bands VALUES (?, ?, ?)",
                [(band, (fingerprint >> (band * 8)) & 0xFF, digest) for band in range(8)],
            )
            unique_count += 1

        try:
            with raw_path.open("r", encoding="utf-8-sig", newline=None) as stream:
                while True:
                    line = stream.readline(200_001)
                    if not line:
                        break
                    normalized_line = line.rstrip("\r\n")
                    if skip_long_paragraph:
                        if not normalized_line.strip():
                            skip_long_paragraph = False
                        continue
                    if normalized_line.strip():
                        paragraph_chars += len(normalized_line)
                        if paragraph_chars > 200_000 or len(line) > 200_000:
                            filtered["document_exceeds_200000_characters"] = filtered.get("document_exceeds_200000_characters", 0) + 1
                            paragraph.clear()
                            paragraph_chars = 0
                            skip_long_paragraph = True
                            continue
                        paragraph.append(normalized_line)
                    elif paragraph:
                        consider("\n".join(paragraph))
                        paragraph.clear()
                        paragraph_chars = 0
            if skip_long_paragraph:
                skip_long_paragraph = False
            if paragraph:
                consider("\n".join(paragraph))
            connection.commit()
            if unique_count < 2:
                raise ValueError("source needs at least two unique, quality-approved documents")
            validation_count = max(1, min(unique_count - 1, round(unique_count * validation_fraction)))
            train_path = staged_output / "train.txt"
            validation_path = staged_output / "validation.txt"
            train_digest = hashlib.sha256()
            validation_digest = hashlib.sha256()
            train_count = 0
            with train_path.open("wb") as train_stream, validation_path.open("wb") as validation_stream:
                for index, (_, document) in enumerate(connection.execute(
                    "SELECT sort_key, body FROM documents ORDER BY sort_key"
                )):
                    is_validation = index < validation_count
                    payload = (document + "\n\n").encode("utf-8")
                    destination = validation_stream if is_validation else train_stream
                    digest = validation_digest if is_validation else train_digest
                    destination.write(payload)
                    digest.update(payload)
                    if not is_validation:
                        train_count += 1
            if raw_path.stat().st_size != raw_size or _hash_file(raw_path)[0] != raw_hash:
                raise ValueError("input changed while it was being prepared")
            manifest: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "dataset_kind": "language-pretraining-stream",
                "source": source.strip(),
                "source_url": source_url.strip(),
                "license": license_name.strip(),
                "license_url": license_url.strip(),
                "language": language,
                "language_detector": "english-portuguese-stopword-heuristic-v1",
                "raw_sha256": raw_hash,
                "raw_bytes": raw_size,
                "documents_before_filtering": documents_seen,
                "documents_filtered": filtered,
                "exact_duplicates_removed": exact_removed,
                "near_duplicates_removed": near_removed,
                "deduplication": {"method": "sqlite exact SHA-256 and 64-bit SimHash-4gram band index", "maximum_hamming_distance": 3},
                "documents_after_filtering": unique_count,
                "train_documents": train_count,
                "validation_documents": validation_count,
                "validation_fraction": validation_fraction,
                "split_seed": split_seed,
                "train_sha256": train_digest.hexdigest(),
                "validation_sha256": validation_digest.hexdigest(),
            }
            manifest["dataset_id"] = "sha256:" + sha256_bytes(canonical_json(manifest))
            (staged_output / "manifest.json").write_bytes(canonical_json(manifest) + b"\n")
            connection.close()
            os.replace(staged_output, target)
            return manifest
        finally:
            connection.close()
