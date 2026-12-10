from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .config import ModelConfig
from .dataset import canonical_json, sha256_bytes
from .model import VelveteenLM

CHECKPOINT_SCHEMA = 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checkpoint(path: str | Path) -> Path:
    target = Path(path)
    if target.is_dir() and (target / "latest.json").is_file():
        pointer = json.loads((target / "latest.json").read_text(encoding="utf-8"))
        resolved = (target / pointer["path"]).resolve()
        if target.resolve() not in resolved.parents:
            raise ValueError("checkpoint pointer escapes run directory")
        return resolved
    if target.is_dir() and (target / "metadata.json").is_file():
        return target
    raise FileNotFoundError(f"no checkpoint metadata found at {target}")


def read_checkpoint_metadata(path: str | Path) -> tuple[Path, dict[str, Any]]:
    target = Path(path)
    pointer = None
    if target.is_dir() and (target / "latest.json").is_file():
        pointer = json.loads((target / "latest.json").read_text(encoding="utf-8"))
    checkpoint_dir = resolve_checkpoint(path)
    metadata = json.loads((checkpoint_dir / "metadata.json").read_text(encoding="utf-8"))
    if pointer is not None and (
        pointer.get("checkpoint_id") != metadata.get("checkpoint_id")
        or pointer.get("step") != metadata.get("step")
    ):
        raise ValueError("latest checkpoint pointer does not match checkpoint metadata")
    return checkpoint_dir, metadata


def verify_checkpoint(checkpoint_dir: Path, metadata: dict[str, Any]) -> None:
    if metadata.get("schema_version") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported checkpoint schema")
    claimed_id = metadata.get("checkpoint_id")
    id_payload = dict(metadata)
    id_payload.pop("checkpoint_id", None)
    if claimed_id != "sha256:" + sha256_bytes(canonical_json(id_payload)):
        raise ValueError("checkpoint metadata hash mismatch")
    files = metadata.get("files", {})
    required_files = {"model.safetensors", "optimizer.safetensors", "runtime.safetensors"}
    if set(files) != required_files:
        raise ValueError("checkpoint artifact manifest is incomplete or contains unknown files")
    for filename, expected_hash in files.items():
        artifact = checkpoint_dir / filename
        if not artifact.is_file() or file_sha256(artifact) != expected_hash:
            raise ValueError(f"checkpoint artifact hash mismatch: {filename}")


def _optimizer_tensors(
    model: VelveteenLM,
    optimizer: torch.optim.Optimizer,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, object]]]:
    parameter_names = {parameter: name for name, parameter in model.named_parameters()}
    tensors: dict[str, torch.Tensor] = {}
    index: dict[str, dict[str, object]] = {}
    for parameter, state in optimizer.state.items():
        name = parameter_names.get(parameter)
        if name is None:
            raise ValueError("optimizer contains a parameter not owned by model")
        fields: dict[str, object] = {}
        for field, value in state.items():
            if isinstance(value, torch.Tensor):
                key = f"{name}::{field}"
                tensors[key] = value.detach().cpu().contiguous()
                fields[field] = {"tensor": key}
            elif isinstance(value, (int, float, str, bool)) or value is None:
                fields[field] = {"value": value}
            else:
                raise TypeError(f"unsupported optimizer state value for {name}.{field}")
        index[name] = fields
    return tensors, index


def save_checkpoint(
    run_dir: str | Path,
    model: VelveteenLM,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    step: int,
    model_config: ModelConfig,
    training_config: dict[str, object],
    tokenizer_id: str,
    dataset_id: str,
    dataset_manifest_hash: str,
    metrics: dict[str, float | int | None],
    parent_checkpoint_ids: list[str] | None = None,
) -> str:
    root = Path(run_dir)
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    name = f"step-{step:08d}"
    final_dir = checkpoints / name
    if final_dir.exists():
        raise FileExistsError(f"immutable checkpoint already exists: {final_dir}")
    temporary_dir = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=checkpoints))
    try:
        model_tensors = {
            key: value.detach().cpu().contiguous()
            for key, value in model.state_dict().items()
        }
        save_file(model_tensors, str(temporary_dir / "model.safetensors"))
        optimizer_tensors, optimizer_index = _optimizer_tensors(model, optimizer)
        save_file(optimizer_tensors or {"__empty__": torch.zeros(0, dtype=torch.uint8)},
                  str(temporary_dir / "optimizer.safetensors"))
        save_file(
            {
                "torch_generator_state": generator.get_state().cpu().contiguous(),
                "torch_global_rng_state": torch.get_rng_state().cpu().contiguous(),
            },
            str(temporary_dir / "runtime.safetensors"),
        )
        files = {
            filename: file_sha256(temporary_dir / filename)
            for filename in ("model.safetensors", "optimizer.safetensors", "runtime.safetensors")
        }
        metadata: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "model_config": model_config.to_dict(),
            "training_config": training_config,
            "tokenizer_id": tokenizer_id,
            "dataset_id": dataset_id,
            "dataset_manifest_hash": dataset_manifest_hash,
            "metrics": metrics,
            "parent_checkpoint_ids": parent_checkpoint_ids or [],
            "optimizer_type": "AdamW",
            "optimizer_state_index": optimizer_index,
            "files": files,
            "torch_version": torch.__version__,
        }
        metadata["checkpoint_id"] = "sha256:" + sha256_bytes(canonical_json(metadata))
        (temporary_dir / "metadata.json").write_bytes(canonical_json(metadata) + b"\n")
        os.replace(temporary_dir, final_dir)
        pointer = {"checkpoint_id": metadata["checkpoint_id"], "step": step, "path": f"checkpoints/{name}"}
        latest_tmp = root / ".latest.json.tmp"
        latest_tmp.write_bytes(canonical_json(pointer) + b"\n")
        os.replace(latest_tmp, root / "latest.json")
        return str(metadata["checkpoint_id"])
    except Exception:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise


def load_checkpoint(
    path: str | Path,
    model: VelveteenLM,
    optimizer: torch.optim.Optimizer | None = None,
    generator: torch.Generator | None = None,
    expected_tokenizer_id: str | None = None,
) -> dict[str, Any]:
    checkpoint_dir, metadata = read_checkpoint_metadata(path)
    verify_checkpoint(checkpoint_dir, metadata)
    if expected_tokenizer_id is not None and metadata.get("tokenizer_id") != expected_tokenizer_id:
        raise ValueError("checkpoint tokenizer lineage does not match")
    expected_config = model.config.to_dict()
    if metadata.get("model_config") != expected_config:
        raise ValueError("checkpoint model configuration does not match")
    model_tensors = load_file(str(checkpoint_dir / "model.safetensors"), device="cpu")
    current = model.state_dict()
    if set(model_tensors) != set(current):
        raise ValueError("checkpoint model tensor names do not match architecture")
    for name, tensor in model_tensors.items():
        if tensor.shape != current[name].shape or tensor.dtype != current[name].dtype or not torch.isfinite(tensor).all():
            raise ValueError(f"malformed or non-finite model tensor: {name}")
    model.load_state_dict(model_tensors, strict=True)

    if optimizer is not None:
        if metadata.get("optimizer_type") != "AdamW":
            raise ValueError("checkpoint optimizer type is incompatible")
        parameter_by_name = dict(model.named_parameters())
        optimizer_tensors = load_file(str(checkpoint_dir / "optimizer.safetensors"), device="cpu")
        index = metadata.get("optimizer_state_index", {})
        for name, fields in index.items():
            if name not in parameter_by_name:
                raise ValueError(f"optimizer state references unknown parameter: {name}")
            state: dict[str, object] = {}
            parameter = parameter_by_name[name]
            for field, reference in fields.items():
                if "tensor" in reference:
                    key = reference["tensor"]
                    if key not in optimizer_tensors:
                        raise ValueError(f"missing optimizer tensor: {key}")
                    value = optimizer_tensors[key]
                    if not torch.isfinite(value).all():
                        raise ValueError(f"non-finite optimizer tensor: {key}")
                    if field in {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"} and value.shape != parameter.shape:
                        raise ValueError(f"malformed optimizer tensor shape: {key}")
                    if field == "step" and value.numel() != 1:
                        raise ValueError(f"malformed optimizer step: {key}")
                    state[field] = value.to(parameter.device)
                else:
                    state[field] = reference["value"]
            optimizer.state[parameter] = state
    runtime = load_file(str(checkpoint_dir / "runtime.safetensors"), device="cpu")
    if generator is not None:
        generator.set_state(runtime["torch_generator_state"])
    if "torch_global_rng_state" in runtime:
        torch.set_rng_state(runtime["torch_global_rng_state"])
    return metadata
