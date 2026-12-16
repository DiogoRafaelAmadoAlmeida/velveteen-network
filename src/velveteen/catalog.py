"""Only these prepared, versioned resources are eligible for network lessons."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from .dataset import canonical_json, load_prepared_dataset, sha256_bytes
from .language_data import APPROVED_SOURCES, download_source, prepare_approved_source

SPLITS = {
    "pg-alice-11": "sha256:8266d7c1467bfd2aaaf95d59ea9c69abca05a22b5d73c97436cb2362525e9a4c",
    "pg-reader-14668": "sha256:d8588bcf994f15b83f9a4ab43e5e1072f50f0fd236799c2e456e49a49c2b410b",
    "pg-aesop-21": "sha256:99873dc06bb334dd69c8e7a1bf913083410f2f8c1629f632e76df028fa8c5dec",
}
SUBJECTS = ("narrative vocabulary", "elementary reading", "fables and comprehension")
RESOURCES = {
    key: {**asdict(APPROVED_SOURCES[key]), "publisher": "Project Gutenberg",
          "subject": subject, "difficulty": level, "first_stage": 1,
          "pipeline": "velveteen-readers-v2", "revision": APPROVED_SOURCES[key].expected_sha256,
          "dataset_id": SPLITS[key], "redistribution": "disabled"}
    for key, subject, level in zip(SPLITS, SUBJECTS, ("guided", "beginner", "guided"), strict=True)
}
CATALOG_HASH = "sha256:" + sha256_bytes(canonical_json(["readers-v2", RESOURCES]))
CACHE_BYTES = 8 * 1024**2


def acquire_reader(root, key, limit, cancel, rate, quota=CACHE_BYTES):
    """One local writer per cache. Stage atomically, resuming only bounded raw bytes."""
    from .learning_control import exclusive
    if key not in SPLITS or type(quota) is not int or quota <= 0:
        raise ValueError("unapproved training reader or invalid quota")
    root.mkdir(exist_ok=True, parents=True)
    source = APPROVED_SOURCES[key]
    target = root / ("alice" if key == "pg-alice-11" else key)
    with exclusive(root / ".reader.lock"):
        if cancel.is_set():
            raise InterruptedError
        if not target.exists():
            used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
            # Reserve raw, normalized output, manifest and receipt before opening a socket.
            if used + 3 * source.expected_bytes + 16384 > quota:
                raise ValueError("educational cache quota exceeded")
            raw = root / f"gutenberg-{source.ebook_id}.txt"
            receipt = download_source(key, raw, timeout=10, cancel=cancel, rate=rate, max_bytes=limit)
            if cancel.is_set():
                raise InterruptedError
            with TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "prepared"
                manifest = prepare_approved_source(raw, stage, key)
                if manifest["dataset_id"] != SPLITS[key]:
                    raise ValueError("reader differs from approved prepared split")
                (stage / "acquisition.json").write_bytes(canonical_json({
                    "verified_utc": datetime.now(timezone.utc).isoformat(),
                    "status": receipt["status"], "bytes": receipt["bytes"], "catalog": CATALOG_HASH,
                }))
                if cancel.is_set():
                    raise InterruptedError
                stage.rename(target)
        for name in ("manifest.json", "train.txt", "validation.txt"):
            if (target / name).stat().st_size > max(16384, 2 * source.expected_bytes):
                raise ValueError("cached reader too large")
        data = load_prepared_dataset(target)
        if data.manifest["dataset_id"] != SPLITS[key]:
            raise ValueError("unapproved cached reader")
        return data
