from __future__ import annotations

import json
import math
import os
import time
import base64
import hashlib
import tempfile
import zlib
from bisect import bisect_right
from pathlib import Path
from threading import Event
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from .checkpoint import load_checkpoint, save_checkpoint
from .config import ModelConfig, TrainingConfig
from .conversation import encode_supervised_windows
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
    import sys

    if sys.platform == "darwin":
        import subprocess
        try:
            rss = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], timeout=2)
            return int(rss) / 1024
        except (OSError, ValueError, subprocess.SubprocessError):
            return None
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError):
        pass
    return None


def _batch_with_starts(
    stream: torch.Tensor,
    batch_size: int,
    context: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_start = stream.numel() - context
    if max_start < 1:
        raise ValueError(f"token stream needs at least context_length + 1 tokens ({context + 1})")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    offsets = torch.arange(context)
    inputs = stream[starts[:, None] + offsets[None, :]]
    targets = stream[starts[:, None] + offsets[None, :] + 1]
    return inputs, targets, starts


def _batch(stream: torch.Tensor, batch_size: int, context: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, targets, _ = _batch_with_starts(stream, batch_size, context, generator)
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
        lesson_windows=None,
        report_step=None,
        rotate_scratch=False,
    ) -> None:
        self.rotate_scratch = rotate_scratch
        self.lesson_windows = lesson_windows
        self.report_step = report_step
        self.assistant_only = dataset.train_conversations is not None
        if self.assistant_only != (dataset.validation_conversations is not None):
            raise ValueError("conversation training and validation splits must be configured together")
        self.train_windows: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.validation_windows: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.train_window_document_ids: torch.Tensor | None = None
        self.train_document_starts: list[int] = []
        self.train_document_ends: list[int] = []
        self.training_document_count = 0
        self.seen_training_documents: set[int] = set()
        self.document_coverage_complete = False
        if self.assistant_only:
            assert dataset.train_conversations is not None
            assert dataset.validation_conversations is not None
            train_windows = encode_supervised_windows(dataset.train_conversations, tokenizer, model.config.context_length)
            validation_windows = encode_supervised_windows(
                dataset.validation_conversations, tokenizer, model.config.context_length
            )
            self.train_windows = self._tensor_windows(train_windows)
            self.train_window_document_ids = torch.tensor(
                [window.document_index for window in train_windows], dtype=torch.long,
            )
            self.validation_windows = self._tensor_windows(validation_windows)
            self.train_ids = None
            self.validation_ids = None
            self.training_document_count = len(dataset.train_conversations or [])
        elif lesson_windows is not None:
            rows = training_config.steps * training_config.batch_size
            expected = (rows, model.config.context_length)
            if (training_config.gradient_accumulation != 1 or len(lesson_windows) != 3
                    or any(tuple(value.shape) != expected for value in lesson_windows)
                    or lesson_windows[2].dtype != torch.bool):
                raise ValueError("mixed lesson windows differ from the bounded training configuration")
            self.train_ids = None
            self.validation_ids = torch.tensor(tokenizer.encode_documents(dataset.validation_documents))
            if self.validation_ids.numel() <= model.config.context_length:
                raise ValueError("insufficient lesson validation material")
            self.training_document_count = len(dataset.train_documents)
        else:
            train_ids, self.train_document_starts, self.train_document_ends = self._encode_documents_with_spans(
                dataset.train_documents, tokenizer,
            )
            validation_ids = tokenizer.encode_documents(dataset.validation_documents)
            needed = model.config.context_length + 1
            if min(len(train_ids), len(validation_ids)) < needed:
                raise ValueError(
                    f"Training needs at least {needed} tokens in each partition with this checkpoint's tokenizer. "
                    f"Available: training {len(train_ids)}, validation {len(validation_ids)}. "
                    "Add longer, unique paragraphs or use the bundled CC0 dataset, then prepare the dataset again."
                )
            self.train_ids = torch.tensor(train_ids, dtype=torch.long)
            self.validation_ids = torch.tensor(validation_ids, dtype=torch.long)
            self.training_document_count = len(dataset.train_documents)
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

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=training_config.learning_rate,
            weight_decay=training_config.weight_decay,
        )
        self.global_step = 0
        self.parent_checkpoint_ids: list[str] = []
        self.metrics: dict[str, Any] = {}
        self.cumulative_tokens_processed = 0
        self.last_saved_step: int | None = None
        self._start_wall = time.perf_counter()
        self._start_cpu = time.process_time()

        if resume:
            metadata = load_checkpoint(
                self.run_dir, self.model, self.optimizer, self.generator, tokenizer.tokenizer_id
            )
            if lesson_windows is not None and metadata["training_config"] != training_config.to_dict():
                raise ValueError("resume settings differ from interrupted educational assignment")
            if metadata.get("dataset_id") != dataset.manifest.get("dataset_id"):
                raise ValueError("resume dataset differs from checkpoint dataset")
            self.global_step = int(metadata["step"])
            self.metrics = dict(metadata.get("metrics", {}))
            self.cumulative_tokens_processed = int(self.metrics.get("tokens_processed_total", 0) or 0)
            self.parent_checkpoint_ids = [str(metadata["checkpoint_id"])]
            self.last_saved_step = self.global_step
            self._restore_document_progress(metadata)
        elif (self.run_dir / "training-progress.json").exists():
            raise ValueError("a prior training-progress ledger exists; resume its checkpoint or choose a fresh run directory")

    @staticmethod
    def _encode_documents_with_spans(
        documents: list[str], tokenizer: ByteBPETokenizer,
    ) -> tuple[list[int], list[int], list[int]]:
        ids: list[int] = []
        starts: list[int] = []
        ends: list[int] = []
        for document in documents:
            starts.append(len(ids))
            ids.extend(tokenizer.encode(document, add_bos=True, add_eos=True))
            ends.append(len(ids))
        return ids, starts, ends

    def _restore_document_progress(self, metadata: dict[str, Any]) -> None:
        path = self.run_dir / "training-progress.json"
        if not path.exists():
            self.document_coverage_complete = False
            return
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 1_000_000:
            raise ValueError("training progress ledger must be a regular file no larger than 1 MB")
        progress = json.loads(path.read_text(encoding="utf-8"))
        if progress.get("schema_version") != 1 or progress.get("dataset_id") != self.dataset.manifest.get("dataset_id"):
            raise ValueError("training progress ledger does not match this dataset")
        checkpoint_id = progress.get("checkpoint_id")
        latest_id = metadata.get("checkpoint_id")
        parent_ids = metadata.get("parent_checkpoint_ids", [])
        if checkpoint_id != latest_id and checkpoint_id not in parent_ids:
            raise ValueError("training progress ledger does not match this checkpoint lineage")
        expected_step = metadata.get("step") if checkpoint_id == latest_id else None
        if expected_step is not None and progress.get("step") != expected_step:
            raise ValueError("training progress ledger step does not match the checkpoint")
        if progress.get("document_count") != self.training_document_count:
            raise ValueError("training progress ledger document count does not match the dataset")
        encoded = progress.get("seen_documents_zlib_base64")
        if not isinstance(encoded, str):
            raise ValueError("training progress ledger is missing its document coverage")
        try:
            compressed = base64.b64decode(encoded, validate=True)
            expected_size = (self.training_document_count + 7) // 8
            decompressor = zlib.decompressobj()
            bitmap = decompressor.decompress(compressed, expected_size + 1)
            if len(bitmap) != expected_size or decompressor.unconsumed_tail or decompressor.unused_data or not decompressor.eof:
                raise ValueError
        except (ValueError, zlib.error) as error:
            raise ValueError("training progress ledger has invalid document coverage data") from error
        digest = hashlib.sha256(compressed).hexdigest()
        if progress.get("coverage_sha256") != digest:
            raise ValueError("training progress ledger document coverage hash mismatch")
        for index in range(self.training_document_count):
            if bitmap[index // 8] & (1 << (index % 8)):
                self.seen_training_documents.add(index)
        if len(self.seen_training_documents) != progress.get("unique_documents_processed"):
            raise ValueError("training progress ledger document count is inconsistent")
        # Older experiment sidecars used a default of true before coverage was
        # derived from the actual sampled-document bitmap. Recompute from the
        # validated bitmap so that legacy sidecars cannot overstate coverage.
        self.document_coverage_complete = len(self.seen_training_documents) == self.training_document_count
        if checkpoint_id != latest_id:
            self.document_coverage_complete = False

    def _write_document_progress(self, checkpoint_id: str) -> None:
        bitmap = bytearray((self.training_document_count + 7) // 8)
        for index in self.seen_training_documents:
            bitmap[index // 8] |= 1 << (index % 8)
        compressed = zlib.compress(bytes(bitmap), level=6)
        progress = {
            "schema_version": 1,
            "dataset_id": self.dataset.manifest.get("dataset_id"),
            "checkpoint_id": checkpoint_id,
            "step": self.global_step,
            "document_count": self.training_document_count,
            "unique_documents_processed": len(self.seen_training_documents),
            "coverage_complete": self.document_coverage_complete,
            "seen_documents_zlib_base64": base64.b64encode(compressed).decode("ascii"),
            "coverage_sha256": hashlib.sha256(compressed).hexdigest(),
        }
        path = self.run_dir / "training-progress.json"
        payload = json.dumps(progress, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        descriptor, temporary_name = tempfile.mkstemp(prefix=".training-progress-", suffix=".tmp", dir=self.run_dir)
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

    @staticmethod
    def _tensor_windows(windows: list[Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.tensor([window.inputs for window in windows], dtype=torch.long),
            torch.tensor([window.targets for window in windows], dtype=torch.long),
            torch.tensor([window.loss_mask for window in windows], dtype=torch.bool),
        )

    def _sample_batch(
        self,
        windows: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inputs, targets, masks = windows
        indices = torch.randint(inputs.shape[0], (self.config.batch_size,), generator=generator)
        return inputs[indices], targets[indices], masks[indices]

    def _sample_training_batch(
        self, windows: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inputs, targets, masks = windows
        indices = torch.randint(inputs.shape[0], (self.config.batch_size,), generator=self.generator)
        return inputs[indices], targets[indices], masks[indices], indices

    def _remember_text_windows(self, starts: torch.Tensor) -> None:
        context = self.model.config.context_length + 1
        for start_tensor in starts:
            start = int(start_tensor)
            end = start + context
            document_index = bisect_right(self.train_document_starts, start) - 1
            while (
                0 <= document_index < len(self.train_document_starts)
                and self.train_document_starts[document_index] < end
            ):
                if self.train_document_ends[document_index] > start:
                    self.seen_training_documents.add(document_index)
                document_index += 1

    @staticmethod
    def _masked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        per_token = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
        )
        flattened_mask = mask.reshape(-1).to(dtype=per_token.dtype)
        denominator = flattened_mask.sum()
        if denominator <= 0:
            raise ValueError("assistant-only training batch has no response tokens")
        return (per_token * flattened_mask).sum() / denominator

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
        if self.assistant_only:
            assert self.train_windows is not None and self.validation_windows is not None
            for windows in (self.train_windows, self.validation_windows):
                numerator = 0.0
                denominator = 0
                for _ in range(batches):
                    inputs, targets, mask = self._sample_batch(windows, eval_generator)
                    logits = self.model(inputs)
                    loss = self._masked_cross_entropy(logits, targets, mask)
                    token_count = int(mask.sum())
                    numerator += float(loss) * token_count
                    denominator += token_count
                values.append(numerator / max(denominator, 1))
        else:
            assert self.validation_ids is not None
            if self.lesson_windows is not None:
                # The reported train loss must use the same mixed target mask as optimization.
                loss_sum = tokens = 0
                for _ in range(batches):
                    inputs, targets, mask = self._sample_batch(self.lesson_windows, eval_generator)
                    count = int(mask.sum())
                    loss_sum += float(self._masked_cross_entropy(self.model(inputs), targets, mask)) * count
                    tokens += count
                values.append(loss_sum / tokens)
                streams = (self.validation_ids,)
            else:
                assert self.train_ids is not None
                streams = (self.train_ids, self.validation_ids)
            for stream in streams:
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
            "training_objective": "mixed-replay-v1" if self.lesson_windows is not None else "assistant-response-next-token-loss-v1" if self.assistant_only else "next-token-loss-v1",
            "tokens_processed_total": self.cumulative_tokens_processed,
            "training_documents_seen": len(self.seen_training_documents),
            "training_documents_available": self.training_document_count,
            "training_document_coverage_complete": self.document_coverage_complete,
            **self._resource_metrics(),
        }
        line = json.dumps(self.metrics, sort_keys=True)
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    def _save(self) -> str:
        if self.lesson_windows is not None:
            self.metrics["tokens_processed_total"] = self.cumulative_tokens_processed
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
        self._write_document_progress(checkpoint_id)
        if self.rotate_scratch and self.last_saved_step is not None:
            # Only the previous temporary optimizer for this unfinished signed update.
            import shutil
            previous = self.run_dir / "checkpoints" / f"step-{self.last_saved_step:08d}"
            if previous.is_dir() and not previous.is_symlink() and previous.parent.resolve().parent == self.run_dir.resolve():
                shutil.rmtree(previous)
        self.last_saved_step = self.global_step
        self.parent_checkpoint_ids = [checkpoint_id]
        return checkpoint_id

    def run(self, *, deadline: float | None = None, cancel: Event | None = None) -> dict[str, Any]:
        if self.global_step > self.config.steps:
            raise ValueError("checkpoint step is ahead of requested training steps")
        run_started = time.perf_counter()
        self.model.train()
        context = self.model.config.context_length
        total_tokens = 0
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
            step_target_tokens = 0
            for _ in range(self.config.gradient_accumulation):
                if self.lesson_windows is not None:
                    left = step * self.config.batch_size
                    inputs, targets, mask = (x[left:left+self.config.batch_size] for x in self.lesson_windows)
                    step_target_tokens += int(mask.sum())
                    loss = self._masked_cross_entropy(self.model(inputs), targets, mask)
                elif self.assistant_only:
                    assert self.train_windows is not None and self.train_window_document_ids is not None
                    inputs, targets, mask, window_indices = self._sample_training_batch(self.train_windows)
                    self.seen_training_documents.update(
                        int(index) for index in self.train_window_document_ids[window_indices]
                    )
                    self.document_coverage_complete = len(self.seen_training_documents) == self.training_document_count
                    step_target_tokens += int(mask.sum())
                    loss = self._masked_cross_entropy(self.model(inputs), targets, mask)
                else:
                    assert self.train_ids is not None
                    inputs, targets, starts = _batch_with_starts(
                        self.train_ids, self.config.batch_size, context, self.generator,
                    )
                    self._remember_text_windows(starts)
                    self.document_coverage_complete = len(self.seen_training_documents) == self.training_document_count
                    step_target_tokens += inputs.numel()
                    logits = self.model(inputs)
                    loss = torch.nn.functional.cross_entropy(
                        logits.reshape(-1, self.model.config.vocab_size), targets.reshape(-1)
                    )
                (loss / self.config.gradient_accumulation).backward()
            clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()
            self.global_step = step + 1
            total_tokens += step_target_tokens
            self.cumulative_tokens_processed += step_target_tokens
            if self.report_step:
                self.report_step(self.global_step, self.cumulative_tokens_processed)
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
            "tokens_processed": total_tokens,
            "cumulative_tokens_processed": self.cumulative_tokens_processed,
            "unique_documents_processed": len(self.seen_training_documents),
            "training_documents_available": self.training_document_count,
            "document_coverage_complete": self.document_coverage_complete,
            "elapsed_seconds": time.perf_counter() - run_started,
            "checkpoint_id": self.parent_checkpoint_ids[-1] if self.parent_checkpoint_ids else None,
            "model_parameters": self.model.parameter_count(),
            "tokenizer_id": self.tokenizer.tokenizer_id,
            "dataset_id": self.dataset.manifest["dataset_id"],
            "output_dir": str(self.run_dir),
            **self._resource_metrics(),
        }
