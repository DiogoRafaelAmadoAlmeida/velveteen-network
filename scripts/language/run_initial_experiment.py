from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

import torch

from velveteen.config import ModelConfig, TrainingConfig
from velveteen.conversation import read_conversation_jsonl, write_conversation_dataset
from velveteen.dataset import load_prepared_dataset
from velveteen.evaluation import evaluate_generations, evaluate_next_token_loss, evaluate_sessions, tokenizer_metrics
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer
from velveteen.training import Trainer


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number} is not a JSON object")
        rows.append(row)
    return rows


def _measure(
    model: VelveteenLM,
    tokenizer: ByteBPETokenizer,
    datasets: dict[str, Any],
    cases: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    *,
    seed: int,
    max_new_tokens: int,
) -> dict[str, Any]:
    model_losses = {}
    for label, dataset in datasets.items():
        loss = evaluate_next_token_loss(model, tokenizer, dataset.validation_documents, batch_size=4)
        model_losses[label] = {
            "dataset_id": dataset.manifest["dataset_id"],
            "source": dataset.manifest.get("source"),
            "tokenizer_metrics": tokenizer_metrics(tokenizer, dataset.validation_documents),
            **loss,
        }
    return {
        "heldout_language": model_losses,
        "conversation_cases": evaluate_generations(
            model, tokenizer, cases, seed=seed, max_new_tokens=max_new_tokens,
        ),
        "multi_turn_sessions": evaluate_sessions(
            model, tokenizer, sessions, seed=seed + 1000, max_new_tokens=max_new_tokens,
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    for path in (args.pretraining_run, args.conversation_run, args.output):
        if path.exists():
            raise FileExistsError(f"experiment output already exists: {path}")
    pretraining_data = load_prepared_dataset(args.pretraining_dataset)
    heldout_data = load_prepared_dataset(args.heldout_dataset)
    if pretraining_data.manifest["dataset_id"] == heldout_data.manifest["dataset_id"]:
        raise ValueError("training and independent evaluation datasets must have different dataset IDs")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    tokenizer = ByteBPETokenizer.train(
        pretraining_data.train_documents,
        vocab_size=args.vocab_size,
        chat_format=True,
    )
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
    )
    model = VelveteenLM(config)
    datasets = {"alice_withheld_split": pretraining_data, "wizard_independent_holdout": heldout_data}
    cases = _read_jsonl(args.evaluation_cases)
    sessions = _read_jsonl(args.session_cases)
    stages: dict[str, Any] = {
        "random_initialization": _measure(
            model, tokenizer, datasets, cases, sessions,
            seed=args.evaluation_seed, max_new_tokens=args.max_new_tokens,
        ),
    }

    args.pretraining_run.mkdir(parents=True, exist_ok=False)
    tokenizer.save(args.pretraining_run / "tokenizer.json")
    pretraining_config = TrainingConfig(
        steps=args.pretraining_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=max(1, args.pretraining_steps // 20),
        eval_interval=max(1, args.pretraining_steps // 4),
        eval_batches=8,
        checkpoint_interval=args.pretraining_steps,
        seed=args.seed,
        num_threads=args.threads,
    )
    pretraining = Trainer(
        model, pretraining_data, tokenizer, args.pretraining_run, pretraining_config,
    )
    pretraining_started = time.perf_counter()
    pretraining_result = pretraining.run()
    pretraining_result["elapsed_seconds"] = time.perf_counter() - pretraining_started
    pretraining_result["training_config"] = pretraining_config.to_dict()
    pretraining_checkpoint_id = pretraining_result["checkpoint_id"]
    pretraining_result.pop("output_dir", None)
    stages["after_general_language_pretraining"] = _measure(
        model, tokenizer, datasets, cases, sessions,
        seed=args.evaluation_seed, max_new_tokens=args.max_new_tokens,
    )

    conversation_rows = read_conversation_jsonl(args.conversation_input)
    args.conversation_dataset.mkdir(parents=True, exist_ok=False)
    conversation_manifest = write_conversation_dataset(
        ({"messages": row} for row in conversation_rows),
        args.conversation_dataset,
        source="Velveteen authored English educational examples",
        license_name="MIT",
        source_url="",
        validation_fraction=0.2,
        seed=args.seed,
    )
    conversation_data = load_prepared_dataset(args.conversation_dataset)
    args.conversation_run.mkdir(parents=True, exist_ok=False)
    tokenizer.save(args.conversation_run / "tokenizer.json")
    supervised_config = TrainingConfig(
        steps=args.supervised_steps,
        batch_size=args.batch_size,
        learning_rate=args.supervised_learning_rate,
        warmup_steps=max(1, args.supervised_steps // 20),
        eval_interval=max(1, args.supervised_steps // 5),
        eval_batches=8,
        checkpoint_interval=args.supervised_steps,
        seed=args.seed + 1,
        num_threads=args.threads,
    )
    supervised = Trainer(
        model, conversation_data, tokenizer, args.conversation_run, supervised_config,
    )
    supervised.parent_checkpoint_ids = [str(pretraining_checkpoint_id)]
    supervised_started = time.perf_counter()
    supervised_result = supervised.run()
    supervised_result["elapsed_seconds"] = time.perf_counter() - supervised_started
    supervised_result["training_config"] = supervised_config.to_dict()
    supervised_result.pop("output_dir", None)
    stages["after_supervised_conversation_training"] = _measure(
        model, tokenizer, datasets, cases, sessions,
        seed=args.evaluation_seed, max_new_tokens=args.max_new_tokens,
    )

    return {
        "schema_version": 1,
        "experiment": "small English language acquisition and assistant-only SFT",
        "lineage_id": "sha256:" + hashlib.sha256(json.dumps({
            "architecture_version": config.architecture_version,
            "model_config": config.to_dict(),
            "tokenizer_id": tokenizer.tokenizer_id,
        }, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest(),
        "lineage": {
            "architecture_version": config.architecture_version,
            "tokenizer_id": tokenizer.tokenizer_id,
            "tokenizer_schema_version": tokenizer.schema_version,
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "model_config": config.to_dict(),
            "trainable_parameters": model.parameter_count(trainable_only=True),
            "parent_checkpoint_id": pretraining_checkpoint_id,
            "pretraining_checkpoint_id": pretraining_checkpoint_id,
            "supervised_checkpoint_id": supervised_result.get("checkpoint_id"),
        },
        "data": {
            "pretraining_dataset_id": pretraining_data.manifest["dataset_id"],
            "independent_holdout_dataset_id": heldout_data.manifest["dataset_id"],
            "supervised_dataset_id": conversation_manifest["dataset_id"],
            "pretraining_source": pretraining_data.manifest.get("source"),
            "pretraining_license": pretraining_data.manifest.get("license"),
            "independent_holdout_source": heldout_data.manifest.get("source"),
            "independent_holdout_license": heldout_data.manifest.get("license"),
            "supervised_source": conversation_manifest["source"],
            "supervised_license": conversation_manifest["license"],
            "pretraining_train_documents": pretraining_data.manifest.get("train_documents", 0),
            "supervised_train_documents": conversation_manifest.get("train_documents", 0),
            "protected_cases_sha256": hashlib.sha256(args.evaluation_cases.read_bytes()).hexdigest(),
            "protected_sessions_sha256": hashlib.sha256(args.session_cases.read_bytes()).hexdigest(),
        },
        "training": {
            "general_language": pretraining_result,
            "supervised_conversation": supervised_result,
        },
        "stages": stages,
        "limitations": [
            "The experiment uses one small public-domain English novel and a small project-authored dialogue seed set.",
            "The second public-domain novel was withheld from training and used only as an independent evaluation source in this experiment.",
            "This run does not establish broad comprehension, factual reliability, long-context use, or coherent open-domain conversation.",
            "No Holochain conductors or existing pilot services were used or changed.",
        ],
        "network_promotion": {
            "eligible": False,
            "reasons": [
                "This experiment was isolated and did not undergo the existing two-validator approval process.",
                "Assistant-only fine-tuning increased independent Wizard holdout perplexity relative to the preceding pretraining checkpoint.",
                "Conversation answer-key accuracy and multi-turn context-retention results are recorded as measured, including failures.",
            ],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one isolated, from-scratch language and assistant-training experiment.")
    parser.add_argument("--pretraining-dataset", type=Path, required=True)
    parser.add_argument("--heldout-dataset", type=Path, required=True)
    parser.add_argument("--conversation-input", type=Path, required=True)
    parser.add_argument("--conversation-dataset", type=Path, required=True)
    parser.add_argument("--evaluation-cases", type=Path, required=True)
    parser.add_argument("--session-cases", type=Path, required=True)
    parser.add_argument("--pretraining-run", type=Path, required=True)
    parser.add_argument("--conversation-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pretraining-steps", type=int, default=100)
    parser.add_argument("--supervised-steps", type=int, default=30)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--supervised-learning-rate", type=float, default=1e-4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--evaluation-seed", type=int, default=4101)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    args = parser.parse_args()
    report = run(args)
    report["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    snapshot_digest = hashlib.sha256(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    report["snapshot_id"] = "sha256:" + snapshot_digest
    serialized = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
