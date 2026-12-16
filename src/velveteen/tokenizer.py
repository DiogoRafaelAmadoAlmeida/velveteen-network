from __future__ import annotations

import hashlib
import heapq
import json
import os
from pathlib import Path
from typing import Iterable

SPECIAL_TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")
CHAT_SPECIAL_TOKENS = (
    "<|conversation_start|>",
    "<|user|>",
    "<|assistant|>",
    "<|message_end|>",
    "<|conversation_end|>",
)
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


def _learn_merges(documents: list[list[int]], target_merges: int, min_frequency: int) -> tuple[list[bytes], list[tuple[int, int]]]:
    """Learn deterministic BPE merges while updating only affected neighbors."""
    token_ids = [list(document) for document in documents]
    previous = [list(range(-1, len(document) - 1)) for document in token_ids]
    following = [list(range(1, len(document) + 1)) for document in token_ids]
    alive = [[True] * len(document) for document in token_ids]
    for links in following:
        if links:
            links[-1] = -1

    locations: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for document_index, document in enumerate(token_ids):
        for position in range(len(document) - 1):
            pair = (document[position], document[position + 1])
            locations.setdefault(pair, set()).add((document_index, position))

    heap = [(-len(positions), left, right) for (left, right), positions in locations.items()]
    heapq.heapify(heap)

    def enqueue(pair: tuple[int, int]) -> None:
        positions = locations.get(pair)
        if positions:
            heapq.heappush(heap, (-len(positions), pair[0], pair[1]))

    def remove_pair(document_index: int, position: int) -> None:
        right = following[document_index][position]
        if right == -1:
            return
        pair = (token_ids[document_index][position], token_ids[document_index][right])
        pair_locations = locations.get(pair)
        if pair_locations is None:
            raise RuntimeError("BPE pair index is inconsistent")
        pair_locations.remove((document_index, position))
        if not pair_locations:
            del locations[pair]
        else:
            enqueue(pair)

    def add_pair(document_index: int, position: int) -> None:
        right = following[document_index][position]
        if right == -1:
            return
        pair = (token_ids[document_index][position], token_ids[document_index][right])
        locations.setdefault(pair, set()).add((document_index, position))
        enqueue(pair)

    merges: list[tuple[int, int]] = []
    vocab = [bytes([index]) for index in range(256)]
    while len(merges) < target_merges and heap:
        while heap:
            negative_count, left, right = heapq.heappop(heap)
            pair = (left, right)
            pair_locations = locations.get(pair)
            if pair_locations and len(pair_locations) == -negative_count:
                break
        else:
            break
        if len(pair_locations) < min_frequency:
            break

        new_id = 260 + len(merges)
        left_index = left if left < 256 else left - 4
        right_index = right if right < 256 else right - 4
        vocab.append(vocab[left_index] + vocab[right_index])
        merges.append(pair)

        for document_index, position in sorted(pair_locations):
            right_position = following[document_index][position]
            if (
                not alive[document_index][position]
                or right_position == -1
                or not alive[document_index][right_position]
                or token_ids[document_index][position] != left
                or token_ids[document_index][right_position] != right
            ):
                continue

            left_position = previous[document_index][position]
            next_position = following[document_index][right_position]
            for start in (left_position, position, right_position):
                if start != -1:
                    remove_pair(document_index, start)

            token_ids[document_index][position] = new_id
            alive[document_index][right_position] = False
            following[document_index][position] = next_position
            if next_position != -1:
                previous[document_index][next_position] = position
            if left_position != -1:
                following[document_index][left_position] = position
            previous[document_index][position] = left_position

            for start in (left_position, position):
                if start != -1:
                    add_pair(document_index, start)

    return vocab, merges


class ByteBPETokenizer:
    """Small deterministic byte-level BPE tokenizer trained only from supplied text."""

    schema_version = 1

    def __init__(
        self,
        vocab: list[bytes],
        merges: list[tuple[int, int]],
        chat_format: bool = False,
    ) -> None:
        if len(vocab) < 256 or vocab[:256] != [bytes([i]) for i in range(256)]:
            raise ValueError("vocabulary must begin with the 256 byte values")
        self.vocab = vocab
        self.merges = merges
        self.chat_format = chat_format
        self.schema_version = 2 if chat_format else 1
        self._merge_ids = {pair: 260 + i for i, pair in enumerate(merges)}
        for i, (left, right) in enumerate(merges):
            new_id = 260 + i
            if left >= new_id or right >= new_id:
                raise ValueError("merge may only use previously defined tokens")
        self._id_to_bytes = vocab
        self.vocab_size = 260 + len(merges) + (len(CHAT_SPECIAL_TOKENS) if chat_format else 0)
        if self.vocab_size != len(vocab) + 4 + (len(CHAT_SPECIAL_TOKENS) if chat_format else 0):
            raise ValueError("vocabulary and merge count do not match")

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 512,
        min_frequency: int = 2,
        chat_format: bool = False,
    ) -> "ByteBPETokenizer":
        chat_token_count = len(CHAT_SPECIAL_TOKENS) if chat_format else 0
        if vocab_size < 260 + chat_token_count:
            raise ValueError("vocab_size is too small for the requested special-token format")
        if min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")
        documents = [list(text.encode("utf-8")) for text in texts if text]
        if not documents:
            raise ValueError("cannot train a tokenizer on empty text")
        target_merges = vocab_size - 260 - chat_token_count
        vocab, merges = _learn_merges(documents, target_merges, min_frequency)
        return cls(vocab=vocab, merges=merges, chat_format=chat_format)

    @property
    def chat_token_ids(self) -> dict[str, int]:
        if not self.chat_format:
            return {}
        first_id = 260 + len(self.merges)
        return {token: first_id + index for index, token in enumerate(CHAT_SPECIAL_TOKENS)}

    def special_token_id(self, token: str) -> int:
        if token in SPECIAL_TOKENS:
            return 256 + SPECIAL_TOKENS.index(token)
        try:
            return self.chat_token_ids[token]
        except KeyError as exc:
            raise ValueError("tokenizer does not define the requested special token") from exc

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
        chat_ids = {value: key for key, value in self.chat_token_ids.items()}
        for token_id in ids:
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"token id {token_id} is outside vocabulary")
            if 256 <= token_id < 260:
                if skip_special_tokens:
                    continue
                data.extend(SPECIAL_TOKENS[token_id - 256].encode("utf-8"))
            elif token_id in chat_ids:
                if not skip_special_tokens:
                    data.extend(chat_ids[token_id].encode("utf-8"))
            elif token_id < 256:
                data.extend(self._id_to_bytes[token_id])
            else:
                data.extend(self._id_to_bytes[token_id - 4])
        return data.decode("utf-8", errors="replace")

    def _content(self) -> dict[str, object]:
        content = {
            "schema_version": self.schema_version,
            "algorithm": "byte-bpe-v2" if self.chat_format else "byte-bpe-v1",
            "special_tokens": list(SPECIAL_TOKENS),
            "vocab_hex": [token.hex() for token in self.vocab],
            "merges": [list(pair) for pair in self.merges],
        }
        if self.chat_format:
            content["chat_tokens"] = list(CHAT_SPECIAL_TOKENS)
            content["chat_token_ids"] = self.chat_token_ids
        return content

    @property
    def tokenizer_id(self) -> str:
        return "sha256:" + hashlib.sha256(_canonical_json(self._content())).hexdigest()

    def to_dict(self) -> dict[str, object]:
        result = self._content()
        result["tokenizer_id"] = self.tokenizer_id
        return result

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "ByteBPETokenizer":
        version = data.get("schema_version")
        chat_format = version == 2
        expected_algorithm = "byte-bpe-v2" if chat_format else "byte-bpe-v1"
        if version not in {1, 2} or data.get("algorithm") != expected_algorithm:
            raise ValueError("unsupported tokenizer format")
        if data.get("special_tokens") != list(SPECIAL_TOKENS):
            raise ValueError("special-token mapping is incompatible")
        if chat_format and data.get("chat_tokens") != list(CHAT_SPECIAL_TOKENS):
            raise ValueError("conversation-token mapping is incompatible")
        vocab = [bytes.fromhex(value) for value in data["vocab_hex"]]  # type: ignore[index,union-attr]
        merges = [tuple(pair) for pair in data["merges"]]  # type: ignore[index,union-attr]
        tokenizer = cls(vocab=vocab, merges=merges, chat_format=chat_format)  # type: ignore[arg-type]
        if chat_format and data.get("chat_token_ids") != tokenizer.chat_token_ids:
            raise ValueError("conversation-token IDs are incompatible")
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
