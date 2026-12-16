"""Evaluate a fixed private exam once across frozen models. Export only aggregate statistics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from education_material import KNOWLEDGE, READING
from velveteen.checkpoint import load_checkpoint
from velveteen.config import ModelConfig
from velveteen.conversation import encode_chat_prompt
from velveteen.curriculum import CURRICULUM
from velveteen.dataset import load_prepared_dataset
from velveteen.education import ALICE, CATALOG, PROBES
from velveteen.generations import model_identity
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer

METRICS = [metric for stage in CURRICULUM for metric in stage["required_metrics"]]


def load_exam(path, book):
    if path.stat().st_mode & 0o077:
        raise ValueError("use a private exam file with mode 600")
    dataset = load_prepared_dataset(book)
    if dataset.manifest["dataset_id"] != ALICE:
        raise ValueError("provide the pinned literature corpus")
    raw = path.read_bytes()
    groups = json.loads(raw)
    if len(groups) != len(METRICS) or any(len(group) < 3 for group in groups):
        raise ValueError("provide at least three new cases per metric in curriculum order")
    public = "\n".join([*dataset.train_documents, *READING, *KNOWLEDGE,
                        json.dumps([CATALOG, PROBES], ensure_ascii=False),
                        Path("data/language/english_conversations_v1.jsonl").read_text(),
                        *(p.read_text() for p in Path("data/evaluation").glob("*.jsonl"))]).casefold()
    seen = set()
    for group in groups:
        for question, answer in group:
            key = question.strip().casefold()
            if not key or not answer.strip() or key in seen or key in public:
                raise ValueError("empty, repeated or public prompt in exam")
            seen.add(key)
    return groups, sha256(raw).hexdigest()


@torch.inference_mode()
def score(run, groups):
    identity = model_identity(run)
    tokenizer = ByteBPETokenizer.load(run / "tokenizer.json")
    model = VelveteenLM(ModelConfig.from_dict(identity["architecture"]))
    load_checkpoint(run, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    model.eval()
    result = {}
    total = correct = tokens = 0
    nll = 0.0
    for name, group in zip(METRICS, groups, strict=True):
        hits = count = 0
        loss = 0.0
        for question, answer in group:
            prompt = encode_chat_prompt([{"role": "user", "content": question}], tokenizer)
            target = tokenizer.encode(answer) + [tokenizer.special_token_id("<|message_end|>")]
            inputs = torch.tensor([(prompt + target)[:-1]])
            if inputs.size(1) > model.config.context_length:
                raise ValueError("exam prompt exceeds context")
            logits = model(inputs)[0, len(prompt)-1:]
            # All positions must match including the first response token and the end marker.
            hits += int(logits.argmax(-1).tolist() == target)
            loss += torch.nn.functional.cross_entropy(logits, torch.tensor(target), reduction="sum").item()
            count += len(target)
        result[name] = {"cases": len(group), "exact": hits, "target_tokens": count, "nll": loss/count}
        total += len(group)
        correct += hits
        tokens += count
        nll += loss
    return {"weight_hash": identity["weight_hash"], "tokenizer": tokenizer.tokenizer_id,
            "cases": total, "exact": correct, "answer_nll": nll/tokens, "metrics": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("exam", "book", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--model", nargs=2, action="append", required=True, metavar=("LABEL", "RUN"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    groups, digest = load_exam(args.exam, args.book)
    if args.output.exists() or len(dict(args.model)) != len(args.model):
        raise ValueError("use a new report and unique frozen model labels")
    results = {label: score(Path(run), groups) for label, run in args.model}
    if len({r["tokenizer"] for r in results.values()}) != 1:
        raise ValueError("use one tokenizer for a paired comparison")
    with args.output.open("x") as stream:
        json.dump({"exam_sha256": digest, "results": results}, stream, indent=2)
        stream.write("\n")
