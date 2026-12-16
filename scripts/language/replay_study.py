"""Evaluate the fixed mixed objective on an isolated copy of the prior model in memory."""
import argparse
import json
import threading
import time
from pathlib import Path

import torch

from education_material import prepare
from velveteen.education import assignment, make_lesson, policy_for, measure, TARGETS
from velveteen.checkpoint import load_checkpoint, read_checkpoint_metadata
from velveteen.config import ModelConfig, TrainingConfig
from velveteen.dataset import load_prepared_dataset
from velveteen.evaluation import evaluate_next_token_loss
from velveteen.generations import model_identity
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer
from velveteen.training import Trainer


def run(seed, alice, wizard, output, steps, threads, practice_stage=1):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    start = time.monotonic()
    book = load_prepared_dataset(alice)
    independent = load_prepared_dataset(wizard)
    if independent.manifest["source_id"] != "pg-wizard-55":
        raise ValueError("use the independent Wizard holdout")
    holdouts = [book, independent, *(load_prepared_dataset(p) for p in prepare(output / "development"))]
    tokenizer = ByteBPETokenizer.load(seed / "tokenizer.json")
    active = model_identity(seed)
    model = VelveteenLM(ModelConfig.from_dict(active["architecture"]))
    load_checkpoint(seed, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    policy = policy_for(["sha256:" + i*64 for i in "1234"])
    # This is an offline sampling comparison. No promotion or network certificate is issued.
    sampling = {**active, "education": {"stage": practice_stage-1, "cursors": {}}}
    plan = assignment(policy, sampling, policy["roster"][0], steps, 2)
    data, windows, seen, available = make_lesson(policy, active, plan, book, tokenizer, threading.Event())
    def evaluate():
        values = {d.manifest["source"]: evaluate_next_token_loss(model, tokenizer, d.validation_documents, batch_size=4)["bits_per_byte"] for d in holdouts}
        return {"bits_per_byte": values, "correct_by_metric": measure(model, tokenizer, 6)}
    before = evaluate()
    tokenizer.save(output / "mixed" / "tokenizer.json")
    config = TrainingConfig(steps=steps, batch_size=2, learning_rate=0.00005, grad_clip=0.5,
                            eval_interval=steps, checkpoint_interval=steps, num_threads=threads)
    trainer = Trainer(model, data, tokenizer, output / "mixed", config, lesson_windows=windows)
    trainer.parent_checkpoint_ids = [read_checkpoint_metadata(seed)[1]["checkpoint_id"]]
    result = trainer.run()
    after = evaluate()
    report = {"offline_practice_stage": practice_stage, "seed": active, "configuration": config.to_dict(), "before": before, "after": after,
              "input_tokens": windows[0].numel(), "target_tokens": result["tokens_processed"],
              "unique_sources_sampled": len(seen), "shard_sources_available": available,
              "training_seconds": result["elapsed_seconds"], "elapsed_seconds": time.monotonic()-start,
              "process_rss_mib": result["process_rss_mib"], "cpu_percent": result["process_cpu_percent_of_one_core"],
              "candidate": model_identity(output / "mixed", active["model_id"]), "evaluation_targets": TARGETS}
    (output / "replay.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("seed","alice","wizard","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--practice-stage", type=int, choices=range(1,8), default=1)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--threads", type=int, default=2)
    run(**vars(parser.parse_args()))
