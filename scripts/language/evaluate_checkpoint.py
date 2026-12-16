from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from velveteen.checkpoint import load_checkpoint, read_checkpoint_metadata
from velveteen.config import ModelConfig
from velveteen.dataset import load_prepared_dataset
from velveteen.evaluation import evaluate_generations, evaluate_next_token_loss, tokenizer_metrics
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer


def _read_cases(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    cases = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid evaluation case on line {line_number}") from exc
        if not isinstance(case, dict):
            raise ValueError(f"evaluation case on line {line_number} is not an object")
        cases.append(case)
    return cases


def evaluate_checkpoint(run: Path, datasets: list[Path], cases: Path | None) -> dict[str, Any]:
    tokenizer = ByteBPETokenizer.load(run / "tokenizer.json")
    _, metadata = read_checkpoint_metadata(run)
    config = ModelConfig.from_dict(metadata["model_config"])
    model = VelveteenLM(config)
    metadata = load_checkpoint(run, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    model.eval()
    torch.set_num_threads(max(1, min(int(metadata.get("training_config", {}).get("num_threads", 2)), 8)))
    reports = []
    for directory in datasets:
        dataset = load_prepared_dataset(directory)
        evaluation_docs = dataset.validation_documents
        loss = evaluate_next_token_loss(model, tokenizer, evaluation_docs)
        reports.append({
            "dataset_id": dataset.manifest["dataset_id"],
            "source": dataset.manifest.get("source"),
            "license": dataset.manifest.get("license"),
            "partition": "validation",
            "dataset_kind": dataset.manifest.get("dataset_kind", "text-pretraining"),
            "tokenizer_metrics": tokenizer_metrics(tokenizer, evaluation_docs),
            "language_metrics": loss,
        })
    generation_report = evaluate_generations(model, tokenizer, _read_cases(cases)) if cases else None
    return {
        "schema_version": 1,
        "checkpoint_id": metadata["checkpoint_id"],
        "parent_checkpoint_ids": metadata.get("parent_checkpoint_ids", []),
        "step": metadata.get("step"),
        "model_config": config.to_dict(),
        "trainable_parameters": model.parameter_count(trainable_only=True),
        "tokenizer_id": tokenizer.tokenizer_id,
        "tokenizer_schema_version": tokenizer.schema_version,
        "tokenizer_vocabulary_size": tokenizer.vocab_size,
        "evaluation_datasets": reports,
        "generation_evaluation": generation_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure held-out language loss and record genuine Velveteen outputs.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, action="append", required=True)
    parser.add_argument("--cases", type=Path, help="optional local JSONL prompt and answer-key suite")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate_checkpoint(args.run, args.dataset, args.cases)
    serialized = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
