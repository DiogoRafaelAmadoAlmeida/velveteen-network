from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from typing import Any

import torch
import torch.nn.functional as F
from cryptography.exceptions import InvalidSignature
from safetensors.torch import load_file, save_file

from .checkpoint import load_checkpoint, read_checkpoint_metadata, save_checkpoint
from .config import ModelConfig, TrainingConfig
from .dataset import PreparedDataset, canonical_json, load_prepared_dataset, sha256_bytes
from .identity import agent_id_from_public_key, load_identity, public_key_bytes, verify_signature
from .model import VelveteenLM
from .tokenizer import ByteBPETokenizer
from .training import Trainer

CONTRIBUTION_SCHEMA = 2
MAX_CONTRIBUTION_BYTES = 128 * 1024 * 1024
MAX_AGGREGATE_BYTES = 512 * 1024 * 1024
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_CONTRIBUTIONS = 16
MAX_LOCAL_STEPS = 1_000_000
MAX_TRAINING_TOKENS = 1_000_000_000
MAX_SAMPLE_COUNT = 10_000_000
MAX_BATCH_SIZE = 1_024
MAX_GRADIENT_ACCUMULATION = 1_024
MAX_EVAL_BATCHES = 1_024
MAX_NUM_THREADS = 64


@dataclass
class VerifiedContribution:
    path: Path
    manifest: dict[str, Any]
    updates: dict[str, torch.Tensor]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 71
        and value.startswith("sha256:")
        and all(char in "0123456789abcdef" for char in value[7:])
    )


def _finite_number(value: object, field: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{field} must be a finite number greater than or equal to {minimum}")
    return result


def _global_l2_norm(tensors: dict[str, torch.Tensor]) -> float:
    squared_norm = 0.0
    for tensor in tensors.values():
        if not torch.isfinite(tensor).all():
            raise ValueError("model update contains a non-finite tensor value")
        squared_norm += float(torch.sum(tensor.to(torch.float64).square()).item())
    norm = math.sqrt(squared_norm)
    if not math.isfinite(norm):
        raise ValueError("model update has a non-finite L2 norm")
    return norm


def create_contribution(
    *,
    base_run: Path,
    dataset_dir: Path,
    identity_path: Path,
    output_dir: Path,
    training_config: TrainingConfig,
    agent_name: str,
    network_parent_id: str | None = None,
    training_deadline: float | None = None,
    cancel: Event | None = None,
    lesson=None, resume_dir: Path | None = None, report_step=None, before_sign=None,
) -> dict[str, Any]:
    output = output_dir.expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"contribution output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    for field in (
        "steps", "batch_size", "gradient_accumulation", "warmup_steps", "eval_interval",
        "eval_batches", "checkpoint_interval", "seed", "num_threads",
    ):
        value = getattr(training_config, field)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"contribution training {field} must be an integer")
    if training_config.steps > MAX_LOCAL_STEPS:
        raise ValueError(f"contribution steps cannot exceed {MAX_LOCAL_STEPS}")
    if training_config.batch_size > MAX_BATCH_SIZE:
        raise ValueError(f"contribution batch size cannot exceed {MAX_BATCH_SIZE}")
    if training_config.gradient_accumulation > MAX_GRADIENT_ACCUMULATION:
        raise ValueError(f"gradient accumulation cannot exceed {MAX_GRADIENT_ACCUMULATION}")
    if training_config.eval_batches > MAX_EVAL_BATCHES:
        raise ValueError(f"evaluation batch count cannot exceed {MAX_EVAL_BATCHES}")
    for field in ("warmup_steps", "eval_interval", "checkpoint_interval"):
        if getattr(training_config, field) > MAX_LOCAL_STEPS:
            raise ValueError(f"contribution training {field} cannot exceed {MAX_LOCAL_STEPS}")
    if training_config.num_threads > MAX_NUM_THREADS:
        raise ValueError(f"CPU thread count cannot exceed {MAX_NUM_THREADS}")
    if not 0 <= training_config.seed <= 2**32 - 1:
        raise ValueError("contribution seed must be between 0 and 2^32 - 1")
    for field in ("learning_rate", "min_lr_ratio", "weight_decay", "grad_clip"):
        value = getattr(training_config, field)
        _finite_number(value, f"training_config.{field}")
    if (training_config.learning_rate <= 0 or training_config.learning_rate > 10
            or not 0 <= training_config.min_lr_ratio <= 1
            or not 0 <= training_config.weight_decay <= 100
            or training_config.grad_clip <= 0 or training_config.grad_clip > 100):
        raise ValueError("contribution learning rate, gradient clip, or weight decay exceeds protocol limits")

    dataset = lesson[0] if lesson is not None else load_prepared_dataset(dataset_dir)
    sample_count = len(dataset.train_documents)
    if sample_count < 1 or sample_count > MAX_SAMPLE_COUNT:
        raise ValueError(f"contribution sample count must be between 1 and {MAX_SAMPLE_COUNT}")
    tokenizer = ByteBPETokenizer.load(base_run / "tokenizer.json")
    _, parent_metadata = read_checkpoint_metadata(base_run)
    model_config = ModelConfig.from_dict(parent_metadata["model_config"])
    if parent_metadata.get("tokenizer_id") != tokenizer.tokenizer_id:
        raise ValueError("base checkpoint and tokenizer lineage do not match")

    model = VelveteenLM(model_config).cpu()
    parent_metadata = load_checkpoint(
        base_run,
        model,
        expected_tokenizer_id=tokenizer.tokenizer_id,
    )
    parent_checkpoint_id = parent_metadata["checkpoint_id"]
    base_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    maximum_update_size = sum(tensor.numel() * 4 for tensor in base_state.values())
    if maximum_update_size > MAX_CONTRIBUTION_BYTES:
        raise ValueError(f"model update exceeds the {MAX_CONTRIBUTION_BYTES}-byte protocol limit")
    planned_training_tokens = (
        training_config.steps
        * training_config.batch_size
        * model_config.context_length
        * training_config.gradient_accumulation
    )
    if planned_training_tokens > MAX_TRAINING_TOKENS:
        raise ValueError(f"contribution training tokens cannot exceed {MAX_TRAINING_TOKENS}")

    identity = load_identity(identity_path)
    public_key = public_key_bytes(identity)
    agent_id = agent_id_from_public_key(public_key)
    agent_name = agent_name.strip()
    if len(agent_name) > 80:
        raise ValueError("agent name must be at most 80 characters")
    dataset_source = dataset.manifest.get("source")
    dataset_license = dataset.manifest.get("license")
    if not isinstance(dataset_source, str) or not 1 <= len(dataset_source) <= 500:
        raise ValueError("dataset source must be a non-empty string of at most 500 characters")
    if not isinstance(dataset_license, str) or not 1 <= len(dataset_license) <= 200:
        raise ValueError("dataset license must be a non-empty string of at most 200 characters")

    with tempfile.TemporaryDirectory(prefix="velveteen-contribution-") as temporary:
        run_dir = resume_dir or Path(temporary) / "run"
        resume = (run_dir / "latest.json").is_file()
        trainer = Trainer(
            model=model,
            dataset=dataset,
            tokenizer=tokenizer,
            run_dir=run_dir,
            training_config=training_config,
            resume=resume, lesson_windows=lesson[1] if lesson is not None else None, report_step=report_step,
            rotate_scratch=resume_dir is not None,
        )
        if not resume:
            trainer.parent_checkpoint_ids = [str(parent_checkpoint_id)]
        try:
            result = trainer.run(deadline=training_deadline, cancel=cancel)
        except (InterruptedError, TimeoutError):
            if resume_dir and trainer.global_step and trainer.last_saved_step != trainer.global_step:
                trainer.metrics["tokens_processed_total"] = trainer.cumulative_tokens_processed
                if trainer.global_step == trainer.config.steps:
                    trainer._record_metrics(0.0)
                trainer._save()
            raise
        if int(result["step"]) != training_config.steps:
            raise ValueError("contribution training ended before the configured step count")
        trained_state = trainer.model.state_dict()
        updates = {
            name: (trained_state[name].detach().cpu().float() - base_state[name].float()).contiguous()
            for name in sorted(base_state)
        }
        update_norm = _global_l2_norm(updates)
        if before_sign is not None:
            before_sign(updates, update_norm)
            if cancel is not None and cancel.is_set():
                raise InterruptedError("local training stopped before signing")
        local_steps = int(result["step"])
        training_tokens = planned_training_tokens
        raw_metrics = result.get("metrics", {})
        metrics = {
            key: float(raw_metrics[key])
            for key in ("train_loss", "validation_loss", "perplexity")
            if isinstance(raw_metrics, dict) and isinstance(raw_metrics.get(key), (int, float))
            and math.isfinite(float(raw_metrics[key]))
        }

        staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
        try:
            update_path = staging / "update.safetensors"
            save_file(updates, str(update_path), metadata={"format": "velveteen-delta-v1"})
            update_bytes = update_path.stat().st_size
            if update_bytes > MAX_CONTRIBUTION_BYTES:
                raise ValueError(f"update bundle exceeds the {MAX_CONTRIBUTION_BYTES}-byte size limit")
            manifest: dict[str, Any] = {
                "schema_version": CONTRIBUTION_SCHEMA,
                "kind": "velveteen-model-delta",
                "agent_id": agent_id,
                "agent_name": agent_name,
                "public_key": public_key.hex(),
                "parent_checkpoint_id": network_parent_id or str(parent_checkpoint_id),
                "local_checkpoint_id": str(result["checkpoint_id"]),
                "architecture_version": model_config.architecture_version,
                "model_config_sha256": sha256_bytes(canonical_json(model_config.to_dict())),
                "tokenizer_id": tokenizer.tokenizer_id,
                "dataset_id": str(dataset.manifest["dataset_id"]),
                "dataset_manifest_hash": dataset.manifest_hash,
                "dataset_source": dataset_source,
                "dataset_license": dataset_license,
                "training_config": training_config.to_dict(),
                "local_steps": local_steps,
                "training_tokens": training_tokens,
                "sample_count": sample_count,
                "validation_sample_count": len(dataset.validation_documents),
                "metrics": metrics,
                "delta_l2_norm": update_norm,
                "delta_bytes": update_bytes,
                "delta_sha256": _file_sha256(update_path),
                "created_utc": datetime.now(timezone.utc).isoformat(),
            }
            signature = identity.sign(canonical_json(manifest)).hex()
            contribution_id = "sha256:" + sha256_bytes(canonical_json({
                "manifest": manifest,
                "signature": signature,
            }))
            signed_manifest = {
                **manifest,
                "signature": signature,
                "contribution_id": contribution_id,
            }
            (staging / "manifest.json").write_bytes(canonical_json(signed_manifest) + b"\n")
            if cancel is not None and cancel.is_set():
                raise InterruptedError("local training stopped")
            os.rename(staging, output)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    return {
        "contribution_id": contribution_id,
        "agent_id": agent_id,
        "parent_checkpoint_id": network_parent_id or parent_checkpoint_id,
        "local_steps": local_steps,
        "training_tokens": training_tokens,
        "delta_l2_norm": update_norm,
        "output_dir": str(output),
        "metrics": metrics,
    }


def _read_bundle_file(root: Path, filename: str, maximum_size: int) -> Path:
    path = root / filename
    try:
        info = path.lstat()
    except FileNotFoundError as exc:
        raise ValueError(f"contribution bundle is missing {filename}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"contribution bundle {filename} must be a regular file")
    if info.st_size < 1 or info.st_size > maximum_size:
        raise ValueError(f"contribution bundle {filename} exceeds its allowed size")
    return path


def load_and_verify_contribution(
    bundle_dir: Path,
    *,
    expected_parent_id: str,
    expected_model_config_hash: str,
    expected_architecture_version: str,
    expected_tokenizer_id: str,
    expected_context_length: int,
    base_state: dict[str, torch.Tensor],
    max_update_norm: float,
) -> VerifiedContribution:
    root = bundle_dir.expanduser()
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"contribution path must be a real directory: {root}")
    names = {path.name for path in root.iterdir()}
    if names != {"manifest.json", "update.safetensors"}:
        raise ValueError("contribution bundle must contain only manifest.json and update.safetensors")
    manifest_path = _read_bundle_file(root, "manifest.json", MAX_MANIFEST_BYTES)
    update_path = _read_bundle_file(root, "update.safetensors", MAX_CONTRIBUTION_BYTES)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("contribution manifest is not valid UTF-8 JSON") from exc
    if not isinstance(manifest, dict):
        raise ValueError("contribution manifest must be a JSON object")

    required = {
        "schema_version", "kind", "agent_id", "agent_name", "public_key", "parent_checkpoint_id",
        "local_checkpoint_id", "architecture_version", "model_config_sha256", "tokenizer_id", "dataset_id",
        "dataset_manifest_hash", "dataset_source", "dataset_license", "training_config",
        "local_steps", "training_tokens", "sample_count", "validation_sample_count", "metrics",
        "delta_l2_norm", "delta_bytes", "delta_sha256", "created_utc", "signature", "contribution_id",
    }
    if set(manifest) != required:
        raise ValueError("contribution manifest has missing or unrecognized fields")
    if (isinstance(manifest["schema_version"], bool)
            or not isinstance(manifest["schema_version"], int)
            or manifest["schema_version"] != CONTRIBUTION_SCHEMA
            or manifest["kind"] != "velveteen-model-delta"):
        raise ValueError("unsupported contribution bundle schema")
    if (not _sha256_id(manifest["agent_id"])
            or not _sha256_id(manifest["parent_checkpoint_id"])
            or not _sha256_id(manifest["local_checkpoint_id"])):
        raise ValueError("contribution has an invalid agent, parent, or local checkpoint identifier")
    if not _sha256_id(manifest["dataset_id"]):
        raise ValueError("contribution has an invalid dataset identifier")
    for field in ("dataset_manifest_hash", "model_config_sha256", "delta_sha256"):
        value = manifest[field]
        if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"contribution has an invalid {field}")
    if manifest["parent_checkpoint_id"] != expected_parent_id:
        raise ValueError("contribution parent checkpoint does not match the aggregation base")
    if manifest["model_config_sha256"] != expected_model_config_hash:
        raise ValueError("contribution model architecture or configuration is incompatible")
    if manifest["architecture_version"] != expected_architecture_version:
        raise ValueError("contribution architecture version does not match the aggregation base")
    if manifest["tokenizer_id"] != expected_tokenizer_id:
        raise ValueError("contribution tokenizer lineage does not match the aggregation base")
    if not isinstance(manifest["architecture_version"], str) or not manifest["architecture_version"]:
        raise ValueError("contribution architecture version is invalid")
    if not isinstance(manifest["agent_name"], str) or len(manifest["agent_name"]) > 80:
        raise ValueError("contribution agent name is invalid")
    for field, maximum in (("dataset_source", 500), ("dataset_license", 200)):
        value = manifest[field]
        if not isinstance(value, str) or not 1 <= len(value) <= maximum:
            raise ValueError(f"contribution {field} is invalid")
    for field in ("local_steps", "training_tokens", "sample_count", "validation_sample_count", "delta_bytes"):
        value = manifest[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"contribution {field} must be a positive integer")
    if manifest["local_steps"] > MAX_LOCAL_STEPS:
        raise ValueError("contribution local_steps exceeds the protocol limit")
    if manifest["training_tokens"] > MAX_TRAINING_TOKENS:
        raise ValueError("contribution training_tokens exceeds the protocol limit")
    if manifest["sample_count"] > MAX_SAMPLE_COUNT:
        raise ValueError("contribution sample_count exceeds the protocol limit")
    if manifest["validation_sample_count"] > MAX_SAMPLE_COUNT:
        raise ValueError("contribution validation_sample_count exceeds the protocol limit")
    if manifest["delta_bytes"] != update_path.stat().st_size:
        raise ValueError("contribution delta size does not match its manifest")
    if _file_sha256(update_path) != manifest["delta_sha256"]:
        raise ValueError("contribution delta SHA-256 does not match its manifest")

    public_hex = manifest["public_key"]
    signature_hex = manifest["signature"]
    if (not isinstance(public_hex, str) or len(public_hex) != 64
            or any(char not in "0123456789abcdef" for char in public_hex)):
        raise ValueError("contribution public key is malformed")
    if (not isinstance(signature_hex, str) or len(signature_hex) != 128
            or any(char not in "0123456789abcdef" for char in signature_hex)):
        raise ValueError("contribution signature is malformed")
    try:
        public_key = bytes.fromhex(public_hex)
        signature = bytes.fromhex(signature_hex)
    except ValueError as exc:
        raise ValueError("contribution public key or signature is not valid hexadecimal") from exc
    if agent_id_from_public_key(public_key) != manifest["agent_id"]:
        raise ValueError("contribution agent ID does not match its public key")
    unsigned_manifest = {key: value for key, value in manifest.items() if key not in {"signature", "contribution_id"}}
    try:
        verify_signature(public_key, signature, canonical_json(unsigned_manifest))
    except InvalidSignature as exc:
        raise ValueError("contribution signature verification failed") from exc
    expected_contribution_id = "sha256:" + sha256_bytes(canonical_json({
        "manifest": unsigned_manifest,
        "signature": signature_hex,
    }))
    if not _sha256_id(manifest["contribution_id"]) or manifest["contribution_id"] != expected_contribution_id:
        raise ValueError("contribution content identifier does not match its signed manifest")

    metrics = manifest["metrics"]
    if not isinstance(metrics, dict) or set(metrics) - {"train_loss", "validation_loss", "perplexity"}:
        raise ValueError("contribution metrics are malformed")
    for key, value in metrics.items():
        _finite_number(value, f"metrics.{key}")
    if not isinstance(manifest["created_utc"], str) or len(manifest["created_utc"]) > 64:
        raise ValueError("contribution timestamp is malformed")
    training = manifest["training_config"]
    training_fields = {
        "steps", "batch_size", "gradient_accumulation", "learning_rate", "min_lr_ratio",
        "warmup_steps", "weight_decay", "grad_clip", "eval_interval", "eval_batches",
        "checkpoint_interval", "seed", "num_threads",
    }
    if not isinstance(training, dict) or set(training) != training_fields:
        raise ValueError("contribution training configuration is incomplete")
    steps = training.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= MAX_LOCAL_STEPS:
        raise ValueError("contribution training steps are outside the protocol limit")
    if steps != manifest["local_steps"]:
        raise ValueError("contribution step count does not match its training configuration")
    for field, maximum in (
        ("batch_size", MAX_BATCH_SIZE),
        ("gradient_accumulation", MAX_GRADIENT_ACCUMULATION),
        ("eval_batches", MAX_EVAL_BATCHES),
        ("num_threads", MAX_NUM_THREADS),
    ):
        value = training.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
            raise ValueError(f"contribution training {field} is outside the protocol limit")
    for field in ("warmup_steps", "eval_interval", "eval_batches", "checkpoint_interval"):
        value = training.get(field)
        minimum = 0 if field == "warmup_steps" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"contribution training {field} is invalid")
        if value > MAX_LOCAL_STEPS:
            raise ValueError(f"contribution training {field} exceeds the protocol limit")
    for field in ("learning_rate", "min_lr_ratio", "weight_decay", "grad_clip"):
        _finite_number(training.get(field), f"training_config.{field}")
    if (training["learning_rate"] == 0 or training["learning_rate"] > 10
            or training["grad_clip"] == 0 or training["grad_clip"] > 100
            or training["weight_decay"] > 100 or training["min_lr_ratio"] > 1):
        raise ValueError("contribution training schedule or gradient clip is invalid")
    seed = training.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("contribution training seed is invalid")
    expected_training_tokens = (
        manifest["local_steps"]
        * training["batch_size"]
        * expected_context_length
        * training["gradient_accumulation"]
    )
    if manifest["training_tokens"] != expected_training_tokens:
        raise ValueError("training token count does not match the signed training configuration")
    declared_norm = _finite_number(manifest["delta_l2_norm"], "delta_l2_norm")
    if declared_norm > max_update_norm:
        raise ValueError(f"contribution update norm {declared_norm:.6g} exceeds the limit {max_update_norm:.6g}")

    try:
        updates = load_file(str(update_path), device="cpu")
    except Exception as exc:
        raise ValueError("contribution update is not a valid Safetensors file") from exc
    if set(updates) != set(base_state):
        raise ValueError("contribution tensor names do not match the base model")
    for name, tensor in updates.items():
        if tensor.dtype != torch.float32 or tensor.shape != base_state[name].shape:
            raise ValueError(f"contribution tensor shape or dtype is incompatible: {name}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"contribution tensor contains a non-finite value: {name}")
    actual_norm = _global_l2_norm(updates)
    if actual_norm > max_update_norm:
        raise ValueError("measured contribution norm exceeds the configured limit")
    if not math.isclose(actual_norm, declared_norm, rel_tol=1e-5, abs_tol=1e-8):
        raise ValueError("contribution update norm does not match the signed manifest")

    return VerifiedContribution(root, manifest, updates)


def _validation_loss(
    model: VelveteenLM,
    dataset: PreparedDataset,
    tokenizer: ByteBPETokenizer,
    *, cancel=None,
) -> float:
    stream = tokenizer.encode_documents(dataset.validation_documents)
    if len(stream) < 2:
        raise ValueError("evaluation dataset needs at least two validation tokens")
    context = model.config.context_length
    total_loss = 0.0
    total_tokens = 0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(stream) - 1, context):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("evaluation stopped")
            end = min(start + context, len(stream) - 1)
            inputs = torch.tensor([stream[start:end]], dtype=torch.long)
            targets = torch.tensor(stream[start + 1:end + 1], dtype=torch.long)
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, model.config.vocab_size),
                targets.reshape(-1),
                reduction="sum",
            )
            total_loss += float(loss)
            total_tokens += targets.numel()
    if not total_tokens or not math.isfinite(total_loss):
        raise ValueError("evaluation produced an invalid loss")
    return total_loss / total_tokens


def evaluate_individual(base_run: Path, bundle: Path, parent: str, datasets: list[Path],
                        agent: str, contribution: str, max_norm: float, minimum: float) -> list[dict]:
    """Apply one authenticated delta to a fresh parent and score every pinned holdout."""
    _, metadata = read_checkpoint_metadata(base_run)
    config = ModelConfig.from_dict(metadata["model_config"])
    tokenizer = ByteBPETokenizer.load(base_run / "tokenizer.json")
    model = VelveteenLM(config).cpu()
    load_checkpoint(base_run, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    state = model.state_dict()
    verified = load_and_verify_contribution(
        bundle, expected_parent_id=parent, expected_model_config_hash=sha256_bytes(canonical_json(config.to_dict())),
        expected_architecture_version=config.architecture_version, expected_tokenizer_id=tokenizer.tokenizer_id,
        expected_context_length=config.context_length, base_state=state, max_update_norm=max_norm,
    )
    if verified.manifest["agent_id"] != agent or verified.manifest["contribution_id"] != contribution:
        raise ValueError("signed bundle identity differs from the round entry")
    holdouts = [load_prepared_dataset(path) for path in datasets]
    if verified.manifest["dataset_id"] in {item.manifest["dataset_id"] for item in holdouts}:
        raise ValueError("contribution training dataset overlaps the evaluation policy")
    return _score_delta(model, tokenizer, verified.updates, holdouts, minimum)


def evaluate_local_delta(base_run, updates, datasets, minimum, cancel):
    _, metadata = read_checkpoint_metadata(base_run)
    tokenizer = ByteBPETokenizer.load(base_run / "tokenizer.json")
    model = VelveteenLM(ModelConfig.from_dict(metadata["model_config"])).cpu()
    load_checkpoint(base_run, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    return _score_delta(model, tokenizer, updates, datasets, minimum, cancel)


def _score_delta(model, tokenizer, updates, holdouts, minimum, cancel=None):
    state = model.state_dict()
    before = []
    for data in holdouts:
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        before.append(_validation_loss(model, data, tokenizer))
    model.load_state_dict({name: (value.double() + updates[name].double()).to(value.dtype)
                           for name, value in state.items()})
    results = []
    for index, data in enumerate(holdouts):
        if cancel is not None and cancel.is_set():
            raise InterruptedError
        after = _validation_loss(model, data, tokenizer)
        if not math.isfinite(before[index]) or not math.isfinite(after) or before[index] - after < (minimum if index == 0 else 0):
            raise ValueError(f"individual holdout {index + 1} rejected update: {before[index]:.7f} -> {after:.7f}")
        results.append({"dataset_id": data.manifest["dataset_id"], "parent_loss": before[index],
                        "candidate_loss": after})
    return results


def aggregate_contributions(
    *,
    base_run: Path,
    contribution_dirs: list[Path],
    trusted_agent_ids: set[str],
    evaluation_dataset_dir: Path,
    output_dir: Path,
    max_update_norm: float = 10.0,
    max_regression: float = 0.02,
    seed: int = 17,
    network_parent_id: str | None = None,
    experimental_fanout: int | None = None,
) -> dict[str, Any]:
    output = output_dir.expanduser()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"aggregate output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if len(contribution_dirs) < 2:
        raise ValueError("aggregation requires at least two agent contributions")
    if len(contribution_dirs) > MAX_CONTRIBUTIONS:
        raise ValueError(f"aggregation accepts at most {MAX_CONTRIBUTIONS} contributions")
    if not math.isfinite(max_update_norm) or max_update_norm <= 0:
        raise ValueError("maximum update norm must be finite and positive")
    if not math.isfinite(max_regression) or not 0.0 <= max_regression <= 1.0:
        raise ValueError("maximum evaluation regression must be between 0 and 1")
    aggregate_bytes = 0
    for contribution_dir in contribution_dirs:
        try:
            aggregate_bytes += (contribution_dir.expanduser() / "update.safetensors").lstat().st_size
        except OSError as exc:
            raise ValueError(f"cannot inspect contribution update file: {contribution_dir}") from exc
    if aggregate_bytes > MAX_AGGREGATE_BYTES:
        raise ValueError(f"combined contribution updates exceed the {MAX_AGGREGATE_BYTES}-byte round limit")

    tokenizer = ByteBPETokenizer.load(base_run / "tokenizer.json")
    _, parent_metadata = read_checkpoint_metadata(base_run)
    model_config = ModelConfig.from_dict(parent_metadata["model_config"])
    parent_checkpoint_id = str(parent_metadata["checkpoint_id"])
    model_config_hash = sha256_bytes(canonical_json(model_config.to_dict()))
    if parent_metadata.get("tokenizer_id") != tokenizer.tokenizer_id:
        raise ValueError("base checkpoint and tokenizer lineage do not match")

    base_model = VelveteenLM(model_config).cpu()
    parent_metadata = load_checkpoint(
        base_run,
        base_model,
        expected_tokenizer_id=tokenizer.tokenizer_id,
    )
    base_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in base_model.state_dict().items()
    }
    # Read only bounded ordering hints. The signature and exact order are checked again
    # when each Safetensors file is loaded. Never retain all contributors' tensors.
    ordered = []
    for path in contribution_dirs:
        path = path.expanduser()
        if path.is_symlink() or not path.is_dir():
            raise ValueError("contribution path must be a real directory")
        manifest = json.loads(_read_bundle_file(path, "manifest.json", MAX_MANIFEST_BYTES).read_text())
        if (not isinstance(manifest, dict) or not _sha256_id(manifest.get("agent_id"))
                or not _sha256_id(manifest.get("contribution_id"))):
            raise ValueError("invalid contribution ordering fields")
        ordered.append((manifest["agent_id"], manifest["contribution_id"], path))
    if len({a for a, _, _ in ordered}) != len(ordered):
        raise ValueError("each aggregation round must contain one contribution per agent")
    if len({c for _, c, _ in ordered}) != len(ordered):
        raise ValueError("duplicate contribution bundles are not allowed")
    verified = []

    def leaves():
        for agent, cid, path in sorted(ordered):
            item = load_and_verify_contribution(
                path, expected_parent_id=network_parent_id or parent_checkpoint_id,
                expected_model_config_hash=model_config_hash,
                expected_architecture_version=model_config.architecture_version,
                expected_tokenizer_id=tokenizer.tokenizer_id,
                expected_context_length=model_config.context_length, base_state=base_state,
                max_update_norm=max_update_norm)
            if (item.manifest["agent_id"], item.manifest["contribution_id"]) != (agent, cid):
                raise ValueError("contribution changed during verification")
            if agent not in trusted_agent_ids:
                raise ValueError("contribution agent IDs are not on the --trusted-agent allowlist: " + agent)
            verified.append(VerifiedContribution(item.path, item.manifest, {}))
            yield item

    tree = None
    if experimental_fanout is None:
        totals = {k: torch.zeros_like(v, dtype=torch.float64) for k,v in base_state.items()}
        for item in leaves():
            for name, value in item.updates.items():
                totals[name].add_(value.to(torch.float64))
    else:
        from .reduction import reduce_updates
        totals, tree = reduce_updates(leaves(), fanout=experimental_fanout)

    evaluation_dataset = load_prepared_dataset(evaluation_dataset_dir)
    parent_validation_loss = _validation_loss(base_model, evaluation_dataset, tokenizer)
    verified.sort(key=lambda item: (item.manifest["agent_id"], item.manifest["contribution_id"]))

    candidate_state: dict[str, torch.Tensor] = {}
    mean_delta_squares = 0.0
    for name, parent_tensor in base_state.items():
        mean_delta = totals.pop(name) / len(verified)
        mean_delta_squares += float(mean_delta.square().sum().item())
        candidate_tensor = parent_tensor.to(torch.float64) + mean_delta
        if not torch.isfinite(candidate_tensor).all():
            raise ValueError(f"aggregated model contains a non-finite tensor: {name}")
        candidate_state[name] = candidate_tensor.to(dtype=parent_tensor.dtype).contiguous()

    base_model.load_state_dict(candidate_state, strict=True)
    candidate_validation_loss = _validation_loss(base_model, evaluation_dataset, tokenizer)
    relative_change = (
        (candidate_validation_loss - parent_validation_loss) / max(parent_validation_loss, 1e-12)
    )
    if relative_change > max_regression:
        raise ValueError(
            "aggregation rejected by the shared validation gate: "
            f"parent loss {parent_validation_loss:.6f}, candidate loss {candidate_validation_loss:.6f}, "
            f"relative change {relative_change:.2%} exceeds allowed regression {max_regression:.2%}"
        )

    contributors = [
        {
            "agent_id": item.manifest["agent_id"],
            "contribution_id": item.manifest["contribution_id"],
            "dataset_id": item.manifest["dataset_id"],
            "dataset_manifest_hash": item.manifest["dataset_manifest_hash"],
            "local_steps": item.manifest["local_steps"],
            "training_tokens": item.manifest["training_tokens"],
            "delta_l2_norm": item.manifest["delta_l2_norm"],
        }
        for item in verified
    ]
    result_step = int(parent_metadata["step"]) + max(item.manifest["local_steps"] for item in verified)
    round_core = {
        "schema_version": 1,
        "method": "uniform-mean-model-delta-v1" if tree is None else "experimental-counted-tree-v1",
        **({"reduction": tree} if tree else {}),
        "parent_checkpoint_id": parent_checkpoint_id,
        "model_config_sha256": model_config_hash,
        "tokenizer_id": tokenizer.tokenizer_id,
        "contributors": contributors,
        "evaluation_dataset_id": evaluation_dataset.manifest["dataset_id"],
        "evaluation_dataset_manifest_hash": evaluation_dataset.manifest_hash,
        "parent_validation_loss": parent_validation_loss,
        "candidate_validation_loss": candidate_validation_loss,
        "relative_validation_change": relative_change,
        "max_allowed_regression": max_regression,
        "result_step": result_step,
    }
    round_hash = sha256_bytes(canonical_json(round_core))
    round_id = "sha256:" + round_hash
    round_manifest = {
        **round_core,
        "round_id": round_id,
        "round_manifest_hash": round_hash,
    }

    learning_rate = 3e-4
    prior_training = parent_metadata.get("training_config", {})
    if isinstance(prior_training, dict) and isinstance(prior_training.get("learning_rate"), (int, float)):
        learning_rate = float(prior_training["learning_rate"])
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=learning_rate)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    aggregation_training = {
        "method": round_core["method"],
        "contributor_count": len(verified),
        "contribution_ids": [item.manifest["contribution_id"] for item in verified],
        "evaluation_dataset_id": evaluation_dataset.manifest["dataset_id"],
        "parent_checkpoint_id": parent_checkpoint_id,
    }
    metrics = {
        "round": int(parent_metadata["step"]) + 1,
        "contributor_count": len(verified),
        "parent_validation_loss": parent_validation_loss,
        "candidate_validation_loss": candidate_validation_loss,
        "relative_validation_change": relative_change,
        "mean_delta_l2_norm": math.sqrt(mean_delta_squares),
    }

    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.staging-", dir=output.parent))
    try:
        tokenizer.save(staging / "tokenizer.json")
        checkpoint_id = save_checkpoint(
            run_dir=staging,
            model=base_model,
            optimizer=optimizer,
            generator=generator,
            step=result_step,
            model_config=model_config,
            training_config=aggregation_training,
            tokenizer_id=tokenizer.tokenizer_id,
            dataset_id=round_id,
            dataset_manifest_hash=round_hash,
            metrics=metrics,
            parent_checkpoint_ids=[parent_checkpoint_id],
        )
        round_manifest["checkpoint_id"] = checkpoint_id
        (staging / "round_manifest.json").write_bytes(canonical_json(round_manifest) + b"\n")
        os.rename(staging, output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return {
        "round_id": round_id,
        "checkpoint_id": checkpoint_id,
        "parent_checkpoint_id": parent_checkpoint_id,
        "contributors": [item.manifest["agent_id"] for item in verified],
        "parent_validation_loss": parent_validation_loss,
        "candidate_validation_loss": candidate_validation_loss,
        "relative_validation_change": relative_change,
        "output_dir": str(output),
    }
