"""Deterministic local curriculum sharding and measured stage progression."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import canonical_json, load_prepared_dataset, sha256_bytes


PASSING_SCORE = 0.8
MAX_RETENTION_REGRESSION = 0.05

CURRICULUM: tuple[dict[str, Any], ...] = (
    {"id": "language_foundations", "title": "Language foundations", "subjects": ["characters", "punctuation", "common words", "numbers", "everyday expressions"], "required_metrics": ["vocabulary_accuracy", "punctuation_accuracy"]},
    {"id": "grammar", "title": "Grammar and sentence construction", "subjects": ["parts of speech", "agreement", "tense", "questions", "sentence structure"], "required_metrics": ["grammar_accuracy", "sentence_construction_accuracy"]},
    {"id": "reading_comprehension", "title": "Reading and comprehension", "subjects": ["subjects", "relationships", "cause and effect", "basic inference"], "required_metrics": ["reading_comprehension_accuracy", "inference_accuracy"]},
    {"id": "everyday_conversation", "title": "Everyday conversation", "subjects": ["dialogue", "intent", "context retention", "uncertainty"], "required_metrics": ["conversation_relevance", "context_retention_accuracy"]},
    {"id": "instruction_following", "title": "Instruction following", "subjects": ["instructions", "summarization", "rewriting", "classification", "extraction"], "required_metrics": ["instruction_accuracy", "summarization_accuracy"]},
    {"id": "general_knowledge", "title": "General knowledge", "subjects": ["geography", "history", "science", "mathematics", "technology"], "required_metrics": ["knowledge_accuracy", "mathematics_accuracy"]},
    {"id": "multilingual_development", "title": "Multilingual development", "subjects": ["European Portuguese", "English retention"], "required_metrics": ["portuguese_accuracy", "english_retention_accuracy"]},
)
STAGE_IDS = tuple(stage["id"] for stage in CURRICULUM)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _participant_hash(participant_id: str) -> str:
    normalized = participant_id.strip()
    if not normalized or len(normalized) > 256:
        raise ValueError("participant ID must contain 1 to 256 characters")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _new_ledger(participant_hash: str) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "participant_id_hash": participant_hash,
        "current_stage": STAGE_IDS[0],
        "assignments": [],
        "stage_evaluations": {},
        "total_training_tokens": 0,
        "training_documents_processed": 0,
        "document_coverage_complete": True,
        "updated_utc": _utc_now(),
    }


def _read_ledger(path: Path, participant_hash: str) -> dict[str, Any]:
    if not path.exists():
        return _new_ledger(participant_hash)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("curriculum ledger must be a regular file no larger than 1 MB")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != 1 or value.get("participant_id_hash") != participant_hash:
        raise ValueError("curriculum ledger belongs to a different participant or schema")
    if value.get("current_stage") not in STAGE_IDS or not isinstance(value.get("assignments"), list):
        raise ValueError("curriculum ledger structure is invalid")
    return value


def _write_ledger(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass


def list_curriculum() -> list[dict[str, Any]]:
    return [dict(stage, order=index + 1) for index, stage in enumerate(CURRICULUM)]


def curriculum_status(ledger_path: str | Path, participant_id: str) -> dict[str, Any]:
    path = Path(ledger_path)
    value = _read_ledger(path, _participant_hash(participant_id))
    current = next(stage for stage in CURRICULUM if stage["id"] == value["current_stage"])
    return {
        "schema_version": 1,
        "current_stage": current,
        "stage_evaluations": value["stage_evaluations"],
        "assignments": value["assignments"],
        "total_training_tokens": value["total_training_tokens"],
        "training_documents_processed": value["training_documents_processed"],
        "document_coverage_complete": value["document_coverage_complete"],
        "updated_utc": value["updated_utc"],
        "progress_scope": "This participant's local persistent ledger. Shared checkpoint generations and approvals remain governed by the existing Holochain network.",
    }


def assign_dataset_shard(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    ledger_path: str | Path,
    participant_id: str,
    participant_roster: list[str],
    stage_id: str | None = None,
    shard_count: int | None = None,
) -> dict[str, Any]:
    normalized_participants = [item.strip() for item in participant_roster if isinstance(item, str)]
    if len(normalized_participants) != len(participant_roster) or any(not item or len(item) > 256 for item in normalized_participants):
        raise ValueError("participant roster entries must contain 1 to 256 characters")
    if len(set(normalized_participants)) != len(normalized_participants):
        raise ValueError("participant roster entries must be unique after trimming")
    normalized_participants.sort()
    if len(normalized_participants) < 2 or len(normalized_participants) > 1024:
        raise ValueError("participant roster must contain between 2 and 1024 participants")
    if participant_id.strip() not in normalized_participants:
        raise ValueError("the participant ID must appear in the shared participant roster")
    if shard_count is not None and shard_count != len(normalized_participants):
        raise ValueError("shard_count must equal the number of participants in the shared roster")
    shard_count = len(normalized_participants)
    dataset = load_prepared_dataset(dataset_dir)
    participant_hash = _participant_hash(participant_id)
    roster_hash = sha256_bytes(canonical_json(normalized_participants))
    shard_index = normalized_participants.index(participant_id.strip())
    ledger_file = Path(ledger_path)
    ledger = _read_ledger(ledger_file, participant_hash)
    stage = stage_id or ledger["current_stage"]
    if stage not in STAGE_IDS:
        raise ValueError(f"unknown curriculum stage: {stage}")
    if stage != ledger["current_stage"]:
        raise ValueError("a participant can only assign material from its currently unlocked stage")
    parent_dataset_id = str(dataset.manifest["dataset_id"])
    prior = [row for row in ledger["assignments"] if row.get("dataset_id") == parent_dataset_id and row.get("stage_id") == stage]
    target = Path(output_dir)
    outstanding = next((row for row in prior if row.get("status") == "assigned"), None)
    if outstanding is not None:
        if outstanding.get("shard_count") != shard_count or outstanding.get("participant_roster_sha256") != roster_hash:
            raise ValueError("resume the outstanding shard with its originally recorded participant roster")
        if outstanding.get("shard_index") != shard_index:
            raise ValueError("the participant's assigned shard does not match the shared roster")
    elif prior:
        raise ValueError("this participant already completed its deterministic shard for this dataset and stage")

    is_conversation = dataset.train_conversations is not None
    if is_conversation:
        rows = dataset.train_conversations or []
        keyed_rows = sorted(rows, key=lambda row: sha256_bytes(canonical_json(row)))
        selected_conversations = [row for index, row in enumerate(keyed_rows) if index % shard_count == shard_index]
        if not selected_conversations:
            raise ValueError("selected shard has no training conversations; increase the dataset or reduce shard_count")
        def encode_jsonl(conversations: list[list[dict[str, str]]]) -> bytes:
            return b"".join(canonical_json({"messages": row}) + b"\n" for row in conversations)
        train_bytes = encode_jsonl(selected_conversations)
        validation_bytes = encode_jsonl(dataset.validation_conversations or [])
        source_manifest: dict[str, Any] = {
            "schema_version": 2,
            "dataset_kind": "supervised-conversation",
            "source": dataset.manifest.get("source", ""),
            "license": dataset.manifest.get("license", ""),
            "source_url": dataset.manifest.get("source_url", ""),
            "training_objective": "assistant-response-next-token-loss-v1",
            "conversation_count": len(selected_conversations) + len(dataset.validation_conversations or []),
            "train_documents": len(selected_conversations),
            "validation_documents": len(dataset.validation_conversations or []),
        }
        train_name, validation_name = "train.jsonl", "validation.jsonl"
    else:
        ordered_docs = sorted(dataset.train_documents, key=lambda text: sha256_bytes((stage + "\0" + text).encode("utf-8")))
        selected_documents = [text for index, text in enumerate(ordered_docs) if index % shard_count == shard_index]
        if not selected_documents:
            raise ValueError("selected shard has no training documents; increase the dataset or reduce shard_count")
        train_bytes = ("\n\n".join(selected_documents) + "\n").encode("utf-8")
        validation_bytes = ("\n\n".join(dataset.validation_documents) + "\n").encode("utf-8")
        source_manifest = {
            "schema_version": 1,
            "source": dataset.manifest.get("source", ""),
            "license": dataset.manifest.get("license", ""),
            "train_documents": len(selected_documents),
            "validation_documents": len(dataset.validation_documents),
        }
        train_name, validation_name = "train.txt", "validation.txt"

    shard_id = "sha256:" + hashlib.sha256(f"{parent_dataset_id}\0{stage}\0{shard_index}\0{shard_count}".encode()).hexdigest()
    manifest = {
        **source_manifest,
        "dataset_kind": "supervised-conversation" if is_conversation else "text-shard",
        "parent_dataset_id": parent_dataset_id,
        "curriculum_stage": stage,
        "participant_id_hash": participant_hash,
        "participant_roster_sha256": roster_hash,
        "shard_id": shard_id,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "train_sha256": sha256_bytes(train_bytes),
        "validation_sha256": sha256_bytes(validation_bytes),
    }
    manifest["dataset_id"] = "sha256:" + sha256_bytes(canonical_json(manifest))
    if target.exists():
        existing = load_prepared_dataset(target)
        if existing.manifest.get("dataset_id") != manifest["dataset_id"]:
            raise FileExistsError(f"shard output already exists with different content: {target}")
    else:
        target.mkdir(parents=True, exist_ok=False)
        (target / train_name).write_bytes(train_bytes)
        (target / validation_name).write_bytes(validation_bytes)
        (target / "manifest.json").write_bytes(canonical_json(manifest) + b"\n")
    if outstanding is None:
        ledger["assignments"].append({
            "dataset_id": parent_dataset_id,
            "shard_dataset_id": manifest["dataset_id"],
            "shard_id": shard_id,
            "stage_id": stage,
            "shard_index": shard_index,
            "shard_count": shard_count,
            "participant_roster_sha256": roster_hash,
            "documents": source_manifest["train_documents"],
            "status": "assigned",
            "assigned_utc": _utc_now(),
        })
    ledger["updated_utc"] = _utc_now()
    _write_ledger(ledger_file, ledger)
    return {"dataset_id": manifest["dataset_id"], "parent_dataset_id": parent_dataset_id, "shard_id": shard_id,
            "stage_id": stage, "shard_index": shard_index, "shard_count": shard_count,
            "participant_roster_sha256": roster_hash,
            "training_documents": source_manifest["train_documents"], "validation_documents": source_manifest["validation_documents"],
            "status": "resumed" if outstanding is not None else "assigned",
            "output_dir": str(target), "ledger_path": str(ledger_file)}


def complete_dataset_shard(
    ledger_path: str | Path,
    participant_id: str,
    shard_id: str,
    *,
    training_tokens: int,
    documents_processed: int,
    document_coverage_complete: bool = False,
) -> dict[str, Any]:
    if training_tokens < 0 or documents_processed < 0:
        raise ValueError("training token and document counts cannot be negative")
    if not isinstance(document_coverage_complete, bool):
        raise ValueError("document coverage status must be boolean")
    participant_hash = _participant_hash(participant_id)
    path = Path(ledger_path)
    ledger = _read_ledger(path, participant_hash)
    assignment = next((row for row in ledger["assignments"] if row.get("shard_id") == shard_id), None)
    if assignment is None:
        raise ValueError("shard is not assigned in this participant's ledger")
    if assignment["status"] == "complete":
        raise ValueError("shard is already recorded as complete")
    assignment.update({"status": "complete", "completed_utc": _utc_now(), "training_tokens": training_tokens,
                       "documents_processed": documents_processed,
                       "document_coverage_complete": document_coverage_complete})
    ledger["total_training_tokens"] += training_tokens
    ledger["training_documents_processed"] += documents_processed
    ledger["document_coverage_complete"] = ledger["document_coverage_complete"] and document_coverage_complete
    ledger["updated_utc"] = _utc_now()
    _write_ledger(path, ledger)
    return curriculum_status(path, participant_id)


def record_stage_evaluation(
    ledger_path: str | Path,
    participant_id: str,
    stage_id: str,
    metric_scores: dict[str, float],
) -> dict[str, Any]:
    if stage_id not in STAGE_IDS:
        raise ValueError(f"unknown curriculum stage: {stage_id}")
    participant_hash = _participant_hash(participant_id)
    path = Path(ledger_path)
    ledger = _read_ledger(path, participant_hash)
    if stage_id != ledger["current_stage"]:
        raise ValueError("only the current educational stage can be evaluated for progression")
    cleaned: dict[str, float] = {}
    for metric, score in metric_scores.items():
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"metric {metric!r} must be a finite score from 0 to 1")
        cleaned[str(metric)] = float(score)
    spec = next(stage for stage in CURRICULUM if stage["id"] == stage_id)
    missing = [metric for metric in spec["required_metrics"] if metric not in cleaned]
    failed = [metric for metric in spec["required_metrics"] if metric in cleaned and cleaned[metric] < PASSING_SCORE]
    previous_scores: dict[str, float] = {}
    for previous_stage in STAGE_IDS[:STAGE_IDS.index(stage_id)]:
        previous_scores.update(ledger["stage_evaluations"].get(previous_stage, {}).get("scores", {}))
    regressed = {metric: {"previous": previous, "current": cleaned[metric]}
                 for metric, previous in previous_scores.items()
                 if metric in cleaned and cleaned[metric] < previous - MAX_RETENTION_REGRESSION}
    passed = not missing and not failed and not regressed
    ledger["stage_evaluations"][stage_id] = {
        "scores": cleaned,
        "required_metrics": spec["required_metrics"],
        "passing_threshold": PASSING_SCORE,
        "maximum_retention_regression": MAX_RETENTION_REGRESSION,
        "missing_metrics": missing,
        "below_threshold": failed,
        "regressions": regressed,
        "passed": passed,
        "evaluated_utc": _utc_now(),
    }
    if passed and stage_id != STAGE_IDS[-1]:
        ledger["current_stage"] = STAGE_IDS[STAGE_IDS.index(stage_id) + 1]
    ledger["updated_utc"] = _utc_now()
    _write_ledger(path, ledger)
    return curriculum_status(path, participant_id)
