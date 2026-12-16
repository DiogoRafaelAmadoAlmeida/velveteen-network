"""Equal-input offline comparison. Test streams are fixed by design, never submitted."""
import argparse
import json
import time
from pathlib import Path
from threading import Event

import torch

from education_material import prepare
from velveteen import education as ed
from velveteen.catalog import SPLITS, CATALOG_HASH
from velveteen.checkpoint import load_checkpoint
from velveteen.config import ModelConfig, TrainingConfig
from velveteen.conversation import encode_chat_prompt
from velveteen.dataset import load_prepared_dataset, PreparedDataset
from velveteen.evaluation import evaluate_next_token_loss
from velveteen.federation import create_contribution, evaluate_individual, aggregate_contributions
from velveteen.generations import model_identity
from velveteen.identity import create_identity
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer
from velveteen.training import Trainer, _process_rss_mib


@torch.inference_mode()
def score(model, tokenizer, holdouts):
    model.eval()
    answers = []
    for prompts, keys in zip(ed.PROBES, ed.KEYS, strict=True):
        loss = tokens = 0
        for questions, targets in zip(prompts, keys, strict=True):
            for question, answer in zip(questions, targets, strict=True):
                prompt = encode_chat_prompt([{"role": "user", "content": question}], tokenizer)
                target = tokenizer.encode(answer) + [tokenizer.special_token_id("<|message_end|>")]
                logits = model(torch.tensor([(prompt+target)[:-1]]))[0,len(prompt)-1:]
                loss += float(torch.nn.functional.cross_entropy(logits, torch.tensor(target), reduction="sum"))
                tokens += len(target)
        answers.append({"nll": loss/tokens, "targets": tokens})
    return {"exact": ed.measure(model, tokenizer, 6), "development_answers": answers,
            "losses": {k: evaluate_next_token_loss(model, tokenizer, d.validation_documents)
                       for k,d in holdouts.items()}, "rss_mib": _process_rss_mib()}


def run(seed, alice, wizard, readers, output, steps):
    output.mkdir(exist_ok=False, parents=True, mode=0o700)
    torch.set_num_threads(1)
    torch.manual_seed(17)
    started, cpu = time.monotonic(), time.process_time()
    active = model_identity(seed)
    if active["model_id"] != "sha256:9ca85e0d7916c330faa9225ccde9c0fc0dabf1ba0628ef805aeaaade5e8fcbf6":
        raise ValueError("use the verified original language study SFT checkpoint")
    tokenizer = ByteBPETokenizer.load(seed/"tokenizer.json")
    evaluation = prepare(output/"holdouts")
    books = {k: load_prepared_dataset(alice if k == ed.BOOK else readers/k) for k in SPLITS}
    if {k: v.manifest["dataset_id"] for k,v in books.items()} != SPLITS:
        raise ValueError("use the pinned three reader splits")
    holdouts = {"Alice": books[ed.BOOK], "Wizard": load_prepared_dataset(wizard),
                "reading": load_prepared_dataset(evaluation[0]), "knowledge": load_prepared_dataset(evaluation[1])}
    if holdouts["Wizard"].manifest["source_id"] != "pg-wizard-55":
        raise ValueError("wrong independent holdout")

    def initial(path):
        model = VelveteenLM(ModelConfig.from_dict(active["architecture"]))
        load_checkpoint(path, model, expected_tokenizer_id=tokenizer.tokenizer_id)
        return model

    def settings(count):
        return TrainingConfig(steps=count, batch_size=2, num_threads=1, learning_rate=5e-5,
                              grad_clip=0.5, eval_interval=count, checkpoint_interval=count)

    report = {"seed": active["model_id"], "catalog": CATALOG_HASH, "datasets": SPLITS,
              "per_arm_inputs": 3*steps*2*active["architecture"]["context_length"],
              "configuration_per_group": settings(steps).to_dict(), "approved_inputs": 0,
              "baseline": score(initial(seed), tokenizer, holdouts)}

    def save(phase):
        report.update(elapsed=time.monotonic()-started, cpu_seconds=time.process_time()-cpu,
                      output_bytes=sum(f.stat().st_size for f in output.rglob("*") if f.is_file()))
        (output/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        print(phase, report["elapsed"], flush=True)

    save("baseline")
    policy = ed.policy_for(["sha256:" + i*64 for i in "12345678"])
    a = ed.assignment(policy, active, policy["roster"][0], steps*3, 2)
    original = ed.make_lesson(policy, active, a, books[ed.BOOK], tokenizer, Event())
    # Deliberately sample slot zero of each reader. Offline fixtures have no membership rights.
    lessons = []
    for n, (key, book) in enumerate(books.items()):
        plan = {**a, "version": 2, "windows": steps*2, "reader": key, "lane": n*8,
                "lease": "offline-study", "policy": CATALOG_HASH}
        lessons.append(ed.make_lesson(policy, active, plan, book, tokenizer, Event()))
    mixed = tuple(torch.stack([part[1][i] for part in lessons], dim=1).flatten(0,1) for i in range(3))
    data = PreparedDataset([d for part in lessons for d in part[0].train_documents],
                           books[ed.BOOK].validation_documents, {"dataset_id": ed.digest(["offline", CATALOG_HASH])})
    for name, dataset, windows in (("A", original[0], original[1]), ("B", data, mixed)):
        model = initial(seed)
        tokenizer.save(output/name/"tokenizer.json")
        trainer = Trainer(model, dataset, tokenizer, output/name, settings(3*steps), lesson_windows=windows)
        trainer.parent_checkpoint_ids = [active["checkpoint_id"]]
        result = trainer.run()
        report[name] = {**score(model, tokenizer, holdouts), "train_seconds": result["elapsed_seconds"],
                        "targets": result["tokens_processed"], "cpu_percent": result["process_cpu_percent_of_one_core"]}
        save(name)

    report["individual"] = {}
    eligible = {}
    for key, lesson in zip(books, lessons, strict=True):
        began = time.monotonic()
        identity = output/(key+".ed25519")
        agent = create_identity(identity)["agent_id"]
        bundle = output/key
        update = create_contribution(base_run=seed, dataset_dir=output, identity_path=identity, output_dir=bundle,
                     training_config=settings(steps), agent_name="Offline controlled reader study",
                     network_parent_id=active["model_id"], lesson=lesson)
        entry = {"input": update["training_tokens"], "targets": int(lesson[1][2].sum()),
                 "train_and_sign_seconds": time.monotonic()-began, "norm": update["delta_l2_norm"]}
        try:
            entry["independent"] = evaluate_individual(seed, bundle, active["model_id"], evaluation,
                                agent, update["contribution_id"], 10.0, 1e-6)
            eligible[agent] = bundle
        except ValueError as exc:
            entry["excluded"] = str(exc)
        report["individual"][key] = entry
        save(key)
    if len(eligible) < 2:
        report["halt"] = "fewer than two independently eligible updates"
        save("halt")
        return
    for name, arity in (("C", None), ("D", 2)):
        began = time.monotonic()
        try:
            aggregate_contributions(base_run=seed, contribution_dirs=list(eligible.values()),
                trusted_agent_ids=set(eligible), evaluation_dataset_dir=evaluation[0], output_dir=output/name,
                max_regression=0, network_parent_id=active["model_id"], experimental_fanout=arity)
        except ValueError as exc:
            report[name] = {"excluded": str(exc)}
            save(name)
            continue
        elapsed = time.monotonic()-began
        candidate = initial(output/name)
        result = score(candidate, tokenizer, holdouts)
        report[name] = {**result, "reduction_seconds": elapsed, "eligible": len(eligible),
                        "weight_hash": model_identity(output/name, active["model_id"])["weight_hash"]}
        if name == "D" and "weight_hash" in report["C"]:
            reference = initial(output/"C").state_dict()
            report["max_abs_difference"] = max(float((v-reference[k]).abs().max())
                                               for k,v in candidate.state_dict().items())
        save(name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("seed", "alice", "wizard", "readers", "output"):
        cli.add_argument("--"+arg, required=True, type=Path)
    cli.add_argument("--steps", type=int, default=12, choices=range(1,34))
    run(**vars(cli.parse_args()))
