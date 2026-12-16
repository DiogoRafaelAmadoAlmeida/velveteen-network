from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


def canonical_json(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def clean_document(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    cleaned = []
    for char in text:
        if char in "\n\t" or unicodedata.category(char) not in {"Cc", "Cs"}:
            cleaned.append(char)
    return "\n".join(line.rstrip() for line in "".join(cleaned).split("\n")).strip()


def split_documents(text: str) -> list[str]:
    return [part for chunk in re.split(r"\n\s*\n", text) if (part := clean_document(chunk))]


@dataclass(frozen=True)
class PreparedDataset:
    train_documents: list[str]
    validation_documents: list[str]
    manifest: dict[str, object]
    train_conversations: list[list[dict[str, str]]] | None = None
    validation_conversations: list[list[dict[str, str]]] | None = None

    @property
    def manifest_hash(self) -> str:
        return sha256_bytes(canonical_json(self.manifest))


def prepare_dataset(
    input_path: str | Path,
    output_dir: str | Path,
    source: str,
    license_name: str,
    validation_fraction: float = 0.2,
    seed: int = 17,
    max_documents: int | None = None,
) -> dict[str, object]:
    if not source.strip() or not license_name.strip():
        raise ValueError("source and license are required")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    input_path = Path(input_path)
    raw = input_path.read_bytes()
    source_text = raw.decode("utf-8")
    documents = split_documents(source_text)
    if len(documents) < 2:
        raise ValueError("dataset needs at least two non-empty paragraphs for a split")
    unique: list[str] = []
    seen: set[str] = set()
    for document in documents:
        digest = sha256_bytes(document.encode("utf-8"))
        if digest not in seen:
            unique.append(document)
            seen.add(digest)
    if len(unique) < 2:
        raise ValueError("dataset needs at least two unique paragraphs for a split")
    cleaned_unique_documents = len(unique)
    duplicates_removed = len(documents) - cleaned_unique_documents
    if max_documents is not None:
        if max_documents < 2:
            raise ValueError("max_documents must be at least 2")
        unique = unique[:max_documents]

    val_count = max(1, min(len(unique) - 1, round(len(unique) * validation_fraction)))
    shuffled_indices = list(range(len(unique)))
    random.Random(seed).shuffle(shuffled_indices)
    validation_indexes = set(shuffled_indices[:val_count])
    train_docs = [doc for i, doc in enumerate(unique) if i not in validation_indexes]
    val_docs = [doc for i, doc in enumerate(unique) if i in validation_indexes]
    train_text = "\n\n".join(train_docs) + "\n"
    val_text = "\n\n".join(val_docs) + "\n"

    manifest: dict[str, object] = {
        "schema_version": 1,
        "source": source.strip(),
        "license": license_name.strip(),
        "input_sha256": sha256_bytes(raw),
        "cleaned_unique_documents": cleaned_unique_documents,
        "selected_documents": len(unique),
        "max_documents": max_documents,
        "duplicates_removed": duplicates_removed,
        "train_documents": len(train_docs),
        "validation_documents": len(val_docs),
        "validation_fraction": validation_fraction,
        "split_seed": seed,
        "train_sha256": sha256_bytes(train_text.encode("utf-8")),
        "validation_sha256": sha256_bytes(val_text.encode("utf-8")),
    }
    manifest["dataset_id"] = "sha256:" + sha256_bytes(canonical_json(manifest))

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "train.txt").write_text(train_text, encoding="utf-8")
    (target / "validation.txt").write_text(val_text, encoding="utf-8")
    (target / "manifest.json").write_bytes(canonical_json(manifest) + b"\n")
    return manifest


def load_prepared_dataset(directory: str | Path) -> PreparedDataset:
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset_kind") == "supervised-conversation":
        from .conversation import conversation_text, read_conversation_jsonl

        train_bytes = (root / "train.jsonl").read_bytes()
        validation_bytes = (root / "validation.jsonl").read_bytes()
        if sha256_bytes(train_bytes) != manifest["train_sha256"]:
            raise ValueError("conversation training split hash mismatch")
        if sha256_bytes(validation_bytes) != manifest["validation_sha256"]:
            raise ValueError("conversation validation split hash mismatch")
        digest_data = dict(manifest)
        claimed_id = digest_data.pop("dataset_id", None)
        expected_id = "sha256:" + sha256_bytes(canonical_json(digest_data))
        if claimed_id != expected_id:
            raise ValueError("dataset manifest hash mismatch")
        train_conversations = read_conversation_jsonl(root / "train.jsonl")
        validation_conversations = read_conversation_jsonl(root / "validation.jsonl")
        train_documents = [conversation_text(row) for row in train_conversations]
        validation_documents = [conversation_text(row) for row in validation_conversations]
        return PreparedDataset(
            train_documents,
            validation_documents,
            manifest,
            train_conversations=train_conversations,
            validation_conversations=validation_conversations,
        )
    train_text = (root / "train.txt").read_text(encoding="utf-8")
    validation_text = (root / "validation.txt").read_text(encoding="utf-8")
    if sha256_bytes(train_text.encode("utf-8")) != manifest["train_sha256"]:
        raise ValueError("training split hash mismatch")
    if sha256_bytes(validation_text.encode("utf-8")) != manifest["validation_sha256"]:
        raise ValueError("validation split hash mismatch")
    digest_data = dict(manifest)
    claimed_id = digest_data.pop("dataset_id", None)
    expected_id = "sha256:" + sha256_bytes(canonical_json(digest_data))
    if claimed_id != expected_id:
        raise ValueError("dataset manifest hash mismatch")
    return PreparedDataset(split_documents(train_text), split_documents(validation_text), manifest)
