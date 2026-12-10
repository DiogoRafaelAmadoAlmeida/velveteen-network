from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Iterable

SPECIAL_TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")
PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
UNK_ID = 259


def _canonical_json(data: object) -> bytes:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _merge_pair(sequence: list[int], left: int, right: int, new_id: int) -> list[int]:
    merged: list[int] = []
    i = 0
    while i < len(sequence):
        if i + 1 < len(sequence) and sequence[i] == left and sequence[i + 1] == right:
            merged.append(new_id)
            i += 2
        else:
            merged.append(sequence[i])
            i += 1
    return merged


class ByteBPETokenizer:
    """Small deterministic byte-level BPE tokenizer trained only from supplied text."""

    schema_version = 1

    def __init__(self, vocab: list[bytes], merges: list[tuple[int, int]]) -> None:
        if len(vocab) < 256 or vocab[:256] != [bytes([i]) for i in range(256)]:
            raise ValueError("vocabulary must begin with the 256 byte values")
        self.vocab = vocab
        self.merges = merges
        self._merge_ids = {pair: 260 + i for i, pair in enumerate(merges)}
        for i, (left, right) in enumerate(merges):
            new_id = 260 + i
            if left >= new_id or right >= new_id:
                raise ValueError("merge may only use previously defined tokens")
        self._id_to_bytes = vocab
        self.vocab_size = 260 + len(merges)
        if self.vocab_size != len(vocab) + 4:
            raise ValueError("vocabulary and merge count do not match")

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 512,
        min_frequency: int = 2,
    ) -> "ByteBPETokenizer":
        if vocab_size < 260:
            raise ValueError("vocab_size must be at least 260")
        if min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")
        documents = [list(text.encode("utf-8")) for text in texts if text]
        if not documents:
            raise ValueError("cannot train a tokenizer on empty text")
        vocab = [bytes([i]) for i in range(256)]
        merges: list[tuple[int, int]] = []
        target_merges = vocab_size - 260

        while len(merges) < target_merges:
            counts: Counter[tuple[int, int]] = Counter()
            for doc in documents:
                counts.update(zip(doc, doc[1:]))
            if not counts:
                break
            best_pair, frequency = min(counts.items(), key=lambda item: (-item[1], item[0]))
            if frequency < min_frequency:
                break
            new_id = 260 + len(merges)
            left, right = best_pair
            left_index = left if left < 256 else left - 4
            right_index = right if right < 256 else right - 4
            vocab.append(vocab[left_index] + vocab[right_index])
            merges.append(best_pair)
            documents = [_merge_pair(doc, left, right, new_id) for doc in documents]

        return cls(vocab=vocab, merges=merges)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = list(text.encode("utf-8"))
        for rank, (left, right) in enumerate(self.merges):
            ids = _merge_pair(ids, left, right, 260 + rank)
        if add_bos:
            ids.insert(0, BOS_ID)
        if add_eos:
            ids.append(EOS_ID)
        return ids

    def encode_documents(self, documents: Iterable[str]) -> list[int]:
        ids: list[int] = []
        for document in documents:
            ids.extend(self.encode(document, add_bos=True, add_eos=True))
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        data = bytearray()
        for token_id in ids:
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"token id {token_id} is outside vocabulary")
            if 256 <= token_id < 260:
                if skip_special_tokens:
                    continue
                data.extend(SPECIAL_TOKENS[token_id - 256].encode("utf-8"))
            elif token_id < 256:
                data.extend(self._id_to_bytes[token_id])
            else:
                data.extend(self._id_to_bytes[token_id - 4])
        return data.decode("utf-8", errors="replace")

    def _content(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "algorithm": "byte-bpe-v1",
            "special_tokens": list(SPECIAL_TOKENS),
            "vocab_hex": [token.hex() for token in self.vocab],
            "merges": [list(pair) for pair in self.merges],
        }

    @property
    def tokenizer_id(self) -> str:
        return "sha256:" + hashlib.sha256(_canonical_json(self._content())).hexdigest()

    def to_dict(self) -> dict[str, object]:
        result = self._content()
        result["tokenizer_id"] = self.tokenizer_id
        return result

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ByteBPETokenizer":
        if data.get("schema_version") != cls.schema_version or data.get("algorithm") != "byte-bpe-v1":
            raise ValueError("unsupported tokenizer format")
        if data.get("special_tokens") != list(SPECIAL_TOKENS):
            raise ValueError("special-token mapping is incompatible")
        vocab = [bytes.fromhex(value) for value in data["vocab_hex"]]  # type: ignore[index,union-attr]
        merges = [tuple(pair) for pair in data["merges"]]  # type: ignore[index,union-attr]
        tokenizer = cls(vocab=vocab, merges=merges)  # type: ignore[arg-type]
        if data.get("tokenizer_id") != tokenizer.tokenizer_id:
            raise ValueError("tokenizer content hash mismatch")
        return tokenizer

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_bytes(_canonical_json(self.to_dict()) + b"\n")
        os.replace(temporary, target)

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
