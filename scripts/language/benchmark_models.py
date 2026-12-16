from __future__ import annotations

import argparse
import gc
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from velveteen.config import ModelConfig
from velveteen.model import VelveteenLM


CONFIGS = {
    "1m": (128, 5, 4),
    "5m": (256, 6, 4),
    "10m": (320, 8, 8),
    "25m": (384, 14, 8),
    "50m": (512, 16, 8),
}
VOCAB_SIZE = 512
CONTEXT = 128
TRANSFER_LIMIT = 128 * 1024 * 1024


def _rss_mib() -> float:
    if sys.platform.startswith("linux"):
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return os.environ.get("PROCESSOR_IDENTIFIER", "unknown CPU")


def _candidate(name: str) -> dict[str, Any]:
    width, layers, heads = CONFIGS[name]
    config = ModelConfig(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT,
        d_model=width,
        n_layers=layers,
        n_heads=heads,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261215)
        model = VelveteenLM(config)
    parameters = model.parameter_count(trainable_only=True)
    weight_bytes = sum(tensor.numel() * tensor.element_size() for tensor in model.state_dict().values())
    return {
        "target": name,
        "model_config": config.to_dict(),
        "trainable_parameters": parameters,
        "weights_bytes": weight_bytes,
        "resumable_state_lower_bound_bytes": parameters * 12,
        "contribution_tensor_bytes": parameters * 4,
        "contribution_transfer_limit_bytes": TRANSFER_LIMIT,
        "fits_contribution_transfer_limit": parameters * 4 <= TRANSFER_LIMIT,
    }


def _single(name: str, threads: int, measured_steps: int) -> dict[str, Any]:
    torch.set_num_threads(threads)
    result = _candidate(name)
    config = ModelConfig.from_dict(result["model_config"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261215)
        model = VelveteenLM(config).cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    before_rss = _rss_mib()
    batch_size = 1
    inputs = torch.randint(0, config.vocab_size, (batch_size, config.context_length))
    targets = torch.randint(0, config.vocab_size, (batch_size, config.context_length))

    def update() -> None:
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(
            model(inputs).reshape(-1, config.vocab_size), targets.reshape(-1)
        )
        loss.backward()
        clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.train()
    update()  # initialize the optimizer state before timing
    started = time.perf_counter()
    for _ in range(measured_steps):
        update()
    training_seconds = max(time.perf_counter() - started, 1e-9)
    training_tokens_per_second = measured_steps * batch_size * config.context_length / training_seconds

    model.eval()
    prompt = torch.randint(0, config.vocab_size, (1, config.context_length)).tolist()[0]
    generator = torch.Generator(device="cpu").manual_seed(7)
    inference_tokens = 8
    started = time.perf_counter()
    model.generate(prompt, max_new_tokens=inference_tokens, top_k=20, generator=generator, eos_id=-1)
    inference_seconds = max(time.perf_counter() - started, 1e-9)
    inference_tokens_per_second = inference_tokens / inference_seconds

    result.update({
        "threads": threads,
        "batch_size": batch_size,
        "context_length": config.context_length,
        "measured_training_steps": measured_steps,
        "training_tokens_per_second": training_tokens_per_second,
        "training_seconds_per_step": training_seconds / measured_steps,
        "inference_tokens_per_second": inference_tokens_per_second,
        "resident_memory_before_mib": before_rss,
        "resident_memory_after_optimizer_step_mib": _rss_mib(),
    })
    del optimizer, model, inputs, targets
    gc.collect()
    return result


def _run(args: argparse.Namespace) -> dict[str, Any]:
    candidates = []
    for name in CONFIGS:
        child = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--single", name,
             "--threads", str(args.threads), "--steps", str(args.steps)],
            check=True,
            capture_output=True,
            text=True,
        )
        candidates.append(json.loads(child.stdout))
    for item in candidates:
        rate = item["training_tokens_per_second"]
        item["hours_for_10m_tokens"] = 10_000_000 / rate / 3600
        item["days_for_100m_tokens"] = 100_000_000 / rate / 86400
        item["years_for_1b_tokens"] = 1_000_000_000 / rate / (365.25 * 86400)
    return {
        "schema_version": 1,
        "benchmark": "single-process CPU forward/backward and autoregressive generation",
        "cpu": _cpu_name(),
        "logical_cpus": os.cpu_count(),
        "torch_version": torch.__version__,
        "dtype": "float32",
        "batch_size": 1,
        "context_length": CONTEXT,
        "threads": args.threads,
        "training_steps_per_candidate": args.steps,
        "parameter_estimate": "Weights and AdamW state are float32. Activation and Python overhead are measured separately in resident memory.",
        "candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure CPU requirements for candidate Velveteen decoder sizes.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--single", choices=CONFIGS)
    args = parser.parse_args()
    if args.threads < 1 or args.steps < 1:
        parser.error("--threads and --steps must be positive")
    report = _single(args.single, args.threads, args.steps) if args.single else _run(args)
    serialized = json.dumps(report, indent=2, sort_keys=True)
    if args.output and not args.single:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
