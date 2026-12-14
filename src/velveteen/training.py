from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from threading import Event
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ModelConfig, TrainingConfig
from .dataset import PreparedDataset, canonical_json
from .model import VelveteenLM
from .tokenizer import ByteBPETokenizer


def _system_memory() -> tuple[float | None, float | None]:
    try:
        values: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.strip().split()[0])
        total, available = values["MemTotal"], values["MemAvailable"]
        return total / (1024 * 1024), 100.0 * (total - available) / total
    except (OSError, KeyError, ValueError):
        return None, None


def _process_rss_mib() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError):
        pass
    return None


def _batch(stream: torch.Tensor, batch_size: int, context: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = stream.numel() - context
    if max_start < 1:
        raise ValueError(f"token stream needs at least context_length + 1 tokens ({context + 1})")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    offsets = torch.arange(context)
    inputs = stream[starts[:, None] + offsets[None, :]]
    targets = stream[starts[:, None] + offsets[None, :] + 1]
    return inputs, targets


class Trainer:
    def __init__(
        self,
        model: VelveteenLM,
        dataset: PreparedDataset,
        tokenizer: ByteBPETokenizer,
        run_dir: str | Path,
        training_config: TrainingConfig,
        resume: bool = False,
    ) -> None:
        train_ids = tokenizer.encode_documents(dataset.train_documents)
        validation_ids = tokenizer.encode_documents(dataset.validation_documents)
        needed = model.config.context_length + 1
        if min(len(train_ids), len(validation_ids)) < needed:
            raise ValueError(
                f"Training needs at least {needed} tokens in each partition with this checkpoint's tokenizer. "
                f"Available: training {len(train_ids)}, validation {len(validation_ids)}. "
                "Add longer, unique paragraphs or use the bundled CC0 dataset, then prepare the dataset again."
            )
        self.model = model.cpu()
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        provenance_file = self.run_dir / "dataset_manifest.json"
        provenance_bytes = canonical_json(dataset.manifest) + b"\n"
        if provenance_file.exists() and provenance_file.read_bytes() != provenance_bytes:
            raise ValueError("run directory dataset manifest does not match the requested dataset")
        if not provenance_file.exists():
            provenance_file.write_bytes(provenance_bytes)
        self.config = training_config
        torch.set_num_threads(training_config.num_threads)
        self.generator = torch.Generator(device="cpu").manual_seed(training_config.seed)
        torch.manual_seed(training_config.seed)
        torch.use_deterministic_algorithms(True, warn_only=True)

        self.train_ids = torch.tensor(train_ids, dtype=torch.long)
        self.validation_ids = torch.tensor(validation_ids, dtype=torch.long)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )
        self.global_step = 0
        self.parent_checkpoint_ids: list[str] = []
        self.metrics: dict[str, float | int | None] = {}
        self.last_saved_step: int | None = None
        self._start_wall = time.perf_counter()
        self._start_cpu = time.process_time()

        if resume:
            metadata = load_checkpoint(
                self.run_dir, self.model, self.optimizer, self.generator, tokenizer.tokenizer_id
            )
            if metadata.get("dataset_id") != dataset.manifest.get("dataset_id"):
                raise ValueError("resume dataset differs from checkpoint dataset")
            self.global_step = int(metadata["step"])
            self.metrics = dict(metadata.get("metrics", {}))
            self.parent_checkpoint_ids = [str(metadata["checkpoint_id"])]
            self.last_saved_step = self.global_step

    def _learning_rate(self, step: int) -> float:
        warmup = self.config.warmup_steps
        if warmup and step < warmup:
            return self.config.learning_rate * (step + 1) / warmup
        decay_steps = max(1, self.config.steps - warmup)
        progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
        multiplier = self.config.min_lr_ratio + (1.0 - self.config.min_lr_ratio) * (
            0.5 * (1.0 + math.cos(math.pi * progress))
        )
        return self.config.learning_rate * multiplier

    @torch.no_grad()
    def _evaluate(self, batches: int) -> tuple[float, float]:
        self.model.eval()
        eval_generator = torch.Generator(device="cpu").manual_seed(self.config.seed + self.global_step + 1_000_003)
        values = []
        context = self.model.config.context_length
        for stream in (self.train_ids, self.validation_ids):
            losses = []
            for _ in range(batches):
                inputs, targets = _batch(stream, self.config.batch_size, context, eval_generator)
                loss = torch.nn.functional.cross_entropy(
                    self.model(inputs).reshape(-1, self.model.config.vocab_size),
                    targets.reshape(-1),
                )
                losses.append(float(loss))
            values.append(sum(losses) / len(losses))
        self.model.train()
        return values[0], values[1]

    def _resource_metrics(self) -> dict[str, float | int | None]:
        elapsed = max(time.perf_counter() - self._start_wall, 1e-9)
        cpu_seconds = time.process_time() - self._start_cpu
        total_ram, ram_percent = _system_memory()
        return {
            "process_cpu_percent_of_one_core": 100.0 * cpu_seconds / elapsed,
            "process_rss_mib": _process_rss_mib(),
            "system_ram_total_gib": total_ram,
            "system_ram_used_percent": ram_percent,
        }

    def _record_metrics(self, tokens_per_second: float) -> None:
        train_loss, validation_loss = self._evaluate(self.config.eval_batches)
        self.metrics = {
            "step": self.global_step,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "perplexity": math.exp(min(validation_loss, 80.0)),
            "tokens_per_second": tokens_per_second,
            **self._resource_metrics(),
        }
        line = json.dumps(self.metrics, sort_keys=True)
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def _save(self) -> str:
        checkpoint_id = save_checkpoint(
            run_dir=self.run_dir,
            model=self.model,
            optimizer=self.optimizer,
            generator=self.generator,
            step=self.global_step,
            model_config=self.model.config,
            training_config=self.config.to_dict(),
            tokenizer_id=self.tokenizer.tokenizer_id,
            dataset_id=str(self.dataset.manifest["dataset_id"]),
            dataset_manifest_hash=self.dataset.manifest_hash,
            metrics=self.metrics,
            parent_checkpoint_ids=self.parent_checkpoint_ids,
        )
        self.last_saved_step = self.global_step
        self.parent_checkpoint_ids = [checkpoint_id]
        return checkpoint_id

    def run(self, *, deadline: float | None = None, cancel: Event | None = None) -> dict[str, Any]:
        if self.global_step > self.config.steps:
            raise ValueError("checkpoint step is ahead of requested training steps")
        self.model.train()
        context = self.model.config.context_length
        last_report_tokens = 0
        report_start = time.perf_counter()
        for step in range(self.global_step, self.config.steps):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("local training stopped")
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("local training exceeded its time budget")
            learning_rate = self._learning_rate(step)
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate
            self.optimizer.zero_grad(set_to_none=True)
            for _ in range(self.config.gradient_accumulation):
                inputs, targets = _batch(self.train_ids, self.config.batch_size, context, self.generator)
                logits = self.model(inputs)
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, self.model.config.vocab_size), targets.reshape(-1)
                )
                (loss / self.config.gradient_accumulation).backward()
            clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()
            self.global_step = step + 1
            total_tokens = self.global_step * self.config.batch_size * context * self.config.gradient_accumulation
            if self.global_step % self.config.eval_interval == 0 or self.global_step == self.config.steps:
                elapsed = max(time.perf_counter() - report_start, 1e-9)
                tokens_per_second = (total_tokens - last_report_tokens) / elapsed
                self._record_metrics(tokens_per_second)
                report_start = time.perf_counter()
                last_report_tokens = total_tokens
            if self.global_step % self.config.checkpoint_interval == 0:
                self._save()
        if cancel is not None and cancel.is_set():
            raise InterruptedError("local training stopped")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("local training exceeded its time budget")
        if self.last_saved_step != self.global_step:
            self._save()
        return {
            "step": self.global_step,
            "metrics": self.metrics,
            "checkpoint_id": self.parent_checkpoint_ids[-1] if self.parent_checkpoint_ids else None,
            "model_parameters": self.model.parameter_count(),
            "tokenizer_id": self.tokenizer.tokenizer_id,
            "dataset_id": self.dataset.manifest["dataset_id"],
            "output_dir": str(self.run_dir),
            **self._resource_metrics(),
        }
