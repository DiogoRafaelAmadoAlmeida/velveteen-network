from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from velveteen.dataset import load_prepared_dataset
from velveteen.tokenizer import ByteBPETokenizer


PROBES = {
    "punctuation": "Hello, world! Are you ready? Yes; let us begin.",
    "numbers": "There are 2,048 books, 16,384 pages, and 3.14159 examples.",
    "unicode_portuguese": "Olá, ação, coração, crianças, São João — 12345.",
    "unicode_mixed": "Zażółć gęślą jaźń — 日本語 — 🐑",
}


def benchmark(dataset_dir: Path, sizes: list[int]) -> dict[str, Any]:
    dataset = load_prepared_dataset(dataset_dir)
    texts = dataset.train_documents
    train_text = "\n\n".join(texts)
    word_count = sum(len(text.split()) for text in texts)
    rows = []
    for size in sizes:
        started = time.perf_counter()
        tokenizer = ByteBPETokenizer.train(texts, vocab_size=size, chat_format=True)
        training_seconds = time.perf_counter() - started
        token_count = sum(len(tokenizer.encode(text)) for text in texts)
        row = {
            "requested_vocabulary": size,
            "actual_vocabulary": tokenizer.vocab_size,
            "chat_tokens_reserved": len(tokenizer.chat_token_ids),
            "training_seconds": training_seconds,
            "training_documents": len(texts),
            "training_characters": len(train_text),
            "training_tokens": token_count,
            "tokens_per_word": token_count / max(word_count, 1),
            "characters_per_token": len(train_text) / max(token_count, 1),
            "byte_coverage_percent": 100.0,
            "probe_metrics": {},
        }
        for label, probe in PROBES.items():
            ids = tokenizer.encode(probe)
            row["probe_metrics"][label] = {
                "characters": len(probe),
                "tokens": len(ids),
                "characters_per_token": len(probe) / max(len(ids), 1),
                "round_trip": tokenizer.decode(ids) == probe,
            }
        row["model_parameter_overhead_at_d_model_128"] = tokenizer.vocab_size * 128
        rows.append(row)
    return {
        "schema_version": 1,
        "dataset_id": dataset.manifest["dataset_id"],
        "dataset_source": dataset.manifest["source"],
        "tokenizer_version": "byte-bpe-v2-chat",
        "tokenizer_training_split": "train only",
        "minimum_pair_frequency": 2,
        "vocabulary_candidates": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark tokenizer coverage and compression on a prepared corpus.")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=[2048, 4096, 8192, 16384])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = benchmark(args.dataset, args.sizes)
    serialized = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
