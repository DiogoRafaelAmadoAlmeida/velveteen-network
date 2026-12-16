"""Safe structured conversation formatting and assistant-only training targets."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .dataset import canonical_json, clean_document, sha256_bytes
from .tokenizer import ByteBPETokenizer


MAX_CONVERSATION_MESSAGES = 32
MAX_MESSAGE_CHARACTERS = 8_000
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", re.UNICODE)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d(). -]{7,}\d)(?!\w)")


@dataclass(frozen=True)
class EncodedWindow:
    inputs: list[int]
    targets: list[int]
    loss_mask: list[bool]
    document_index: int = 0


def validate_conversation(value: Any) -> list[dict[str, str]]:
    if not isinstance(value, dict) or set(value) != {"messages"}:
        raise ValueError("a conversation row must contain only a messages array")
    messages = value["messages"]
    if not isinstance(messages, list) or not 2 <= len(messages) <= MAX_CONVERSATION_MESSAGES:
        raise ValueError("a conversation must contain 2..32 messages")
    result: list[dict[str, str]] = []
    previous_role: str | None = None
    for item in messages:
        if not isinstance(item, dict) or set(item) != {"role", "content"}:
            raise ValueError("each message must contain only role and content")
        role, content = item["role"], item["content"]
        if role not in {"user", "assistant"}:
            raise ValueError("only user and assistant messages are accepted")
        if role == previous_role:
            raise ValueError("conversation roles must alternate")
        if not isinstance(content, str):
            raise ValueError("message content must be text")
        content = clean_document(content)
        if not content or len(content) > MAX_MESSAGE_CHARACTERS:
            raise ValueError("message content is empty or exceeds the size limit")
        result.append({"role": role, "content": content})
        previous_role = role
    if result[0]["role"] != "user" or result[-1]["role"] != "assistant":
        raise ValueError("a supervised conversation must start with a user and end with an assistant")
    return result


def conversation_text(messages: Iterable[dict[str, str]]) -> str:
    return "\n".join(f"{message['role']}: {message['content']}" for message in messages)


def encode_conversation(
    messages: Iterable[dict[str, str]],
    tokenizer: ByteBPETokenizer,
) -> tuple[list[int], list[bool]]:
    if not tokenizer.chat_format:
        raise ValueError("conversation training requires a versioned chat-format tokenizer")
    validated = validate_conversation({"messages": list(messages)})
    ids = [tokenizer.special_token_id("<|conversation_start|>")]
    targets = [False]
    for message in validated:
        assistant = message["role"] == "assistant"
        ids.append(tokenizer.special_token_id(f"<|{message['role']}|>"))
        targets.append(False)
        text_ids = tokenizer.encode(message["content"])
        ids.extend(text_ids)
        targets.extend([assistant] * len(text_ids))
        ids.append(tokenizer.special_token_id("<|message_end|>"))
        targets.append(assistant)
    ids.append(tokenizer.special_token_id("<|conversation_end|>"))
    targets.append(True)
    return ids, targets


def encode_chat_prompt(
    messages: Iterable[dict[str, str]],
    tokenizer: ByteBPETokenizer,
) -> list[int]:
    """Encode a history for generation without interpreting marker-like user text."""
    if not tokenizer.chat_format:
        raise ValueError("chat prompting requires a versioned chat-format tokenizer")
    normalized = []
    previous_role: str | None = None
    for item in messages:
        if not isinstance(item, dict) or set(item) != {"role", "content"}:
            raise ValueError("each prompt message must contain only role and content")
        role, content = item["role"], item["content"]
        if role not in {"user", "assistant"} or role == previous_role:
            raise ValueError("prompt messages must alternate between user and assistant")
        if not isinstance(content, str) or len(content) > MAX_MESSAGE_CHARACTERS:
            raise ValueError("prompt message exceeds the size limit")
        normalized_content = clean_document(content)
        if role == "user" and not normalized_content:
            raise ValueError("user prompt message is empty")
        normalized.append({"role": role, "content": normalized_content})
        previous_role = role
    if not normalized or normalized[0]["role"] != "user" or normalized[-1]["role"] != "user":
        raise ValueError("a generation prompt must begin with a user message and end with a user message")
    ids = [tokenizer.special_token_id("<|conversation_start|>")]
    for message in normalized:
        ids.append(tokenizer.special_token_id(f"<|{message['role']}|>"))
        ids.extend(tokenizer.encode(message["content"]))
        ids.append(tokenizer.special_token_id("<|message_end|>"))
    ids.append(tokenizer.special_token_id("<|assistant|>"))
    return ids


def encode_supervised_windows(
    conversations: Iterable[Iterable[dict[str, str]]],
    tokenizer: ByteBPETokenizer,
    context_length: int,
) -> list[EncodedWindow]:
    if context_length < 2:
        raise ValueError("context length must be at least two")
    windows: list[EncodedWindow] = []
    for document_index, messages in enumerate(conversations):
        ids, target_flags = encode_conversation(messages, tokenizer)
        target_count = len(ids) - 1
        for start in range(0, target_count, context_length):
            input_ids = ids[start:start + context_length]
            target_ids = ids[start + 1:start + context_length + 1]
            loss_flags = target_flags[start + 1:start + context_length + 1]
            if not any(loss_flags):
                continue
            padding = context_length - len(input_ids)
            input_ids.extend([tokenizer.special_token_id("<|pad|>")] * padding)
            target_ids.extend([tokenizer.special_token_id("<|pad|>")] * (context_length - len(target_ids)))
            loss_flags.extend([False] * (context_length - len(loss_flags)))
            windows.append(EncodedWindow(input_ids, target_ids, loss_flags, document_index))
    if not windows:
        raise ValueError("conversation dataset has no assistant response targets")
    return windows


def write_conversation_dataset(
    conversations: Iterable[dict[str, Any]],
    output_dir: str | Path,
    *,
    source: str,
    license_name: str,
    source_url: str = "",
    validation_fraction: float = 0.2,
    seed: int = 17,
) -> dict[str, Any]:
    """Normalize and reproducibly split reviewed, structured conversation rows."""
    if not source.strip() or not license_name.strip():
        raise ValueError("conversation dataset source and license are required")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation fraction must be between zero and one")
    normalized = []
    contact_filtered = 0
    for item in conversations:
        row = validate_conversation(item)
        if any(_EMAIL_RE.search(message["content"]) or _PHONE_RE.search(message["content"]) for message in row):
            contact_filtered += 1
            continue
        normalized.append(row)
    unique: list[list[dict[str, str]]] = []
    seen: set[str] = set()
    for row in normalized:
        digest = sha256_bytes(canonical_json(row))
        if digest not in seen:
            unique.append(row)
            seen.add(digest)
    exact_duplicates_removed = len(normalized) - len(unique)
    if len(unique) < 2:
        raise ValueError("conversation dataset needs at least two unique rows")

    from .language_data import _deduplicate

    flat = [conversation_text(row) for row in unique]
    deduplicated, _flat_exact, near_removed = _deduplicate(flat)
    deduplicated_set = set(deduplicated)
    unique = [row for row, text in zip(unique, flat, strict=True) if text in deduplicated_set]
    if len(unique) < 2:
        raise ValueError("conversation dataset needs at least two unique rows after near-duplicate filtering")

    import random

    indices = list(range(len(unique)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, min(len(unique) - 1, round(len(unique) * validation_fraction)))
    validation_indices = set(indices[:val_count])
    train_rows = [row for index, row in enumerate(unique) if index not in validation_indices]
    validation_rows = [row for index, row in enumerate(unique) if index in validation_indices]

    def jsonl(rows: list[list[dict[str, str]]]) -> bytes:
        return b"".join(canonical_json({"messages": row}) + b"\n" for row in rows)

    train_bytes, validation_bytes = jsonl(train_rows), jsonl(validation_rows)
    manifest: dict[str, Any] = {
        "schema_version": 2,
        "dataset_kind": "supervised-conversation",
        "source": source.strip(),
        "license": license_name.strip(),
        "source_url": source_url.strip(),
        "training_objective": "assistant-response-next-token-loss-v1",
        "conversation_count": len(unique),
        "train_documents": len(train_rows),
        "validation_documents": len(validation_rows),
        "validation_fraction": validation_fraction,
        "split_seed": seed,
        "duplicate_conversations_removed": exact_duplicates_removed,
        "possible_personal_contact_filtered": contact_filtered,
        "near_duplicate_conversations_removed": near_removed,
        "train_sha256": sha256_bytes(train_bytes),
        "validation_sha256": sha256_bytes(validation_bytes),
    }
    manifest["dataset_id"] = "sha256:" + sha256_bytes(canonical_json(manifest))
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "train.jsonl").write_bytes(train_bytes)
    (target / "validation.jsonl").write_bytes(validation_bytes)
    (target / "manifest.json").write_bytes(canonical_json(manifest) + b"\n")
    return manifest


def read_conversation_jsonl(path: str | Path) -> list[list[dict[str, str]]]:
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid conversation JSON on line {line_number}") from exc
        rows.append(validate_conversation(value))
    if not rows:
        raise ValueError("conversation split is empty")
    return rows
