"""Report held-out literary loss for an approved model with a verified certificate path."""
import argparse
import json
from pathlib import Path

import torch

from velveteen.checkpoint import load_checkpoint
from velveteen.checkpoint_sync import _verified_run
from velveteen.config import ModelConfig
from velveteen.dataset import load_prepared_dataset
from velveteen.education import ALICE, measure
from velveteen.evaluation import evaluate_next_token_loss
from velveteen.generations import ActiveModelRegistry
from velveteen.model import VelveteenLM
from velveteen.synchronization import SyncPolicy
from velveteen.tokenizer import ByteBPETokenizer

WIZARD = "sha256:2ed4b37633393a5e4c9c64dc2717d0d8d56d889f0b3f7fd21819946f095184fc"


def run(registry, generation, alice, wizard, output):
    torch.set_num_threads(1)
    state = ActiveModelRegistry(registry).read()
    policy = SyncPolicy.from_registry(state)
    chain = [row for row in state["history"] if row["action"] in {"activate", "synchronize"}]
    if not policy.education or not 1 <= generation <= len(chain):
        raise ValueError("specify an approved educational generation")
    manifest = policy.verify_chain(chain[:generation])
    selected = chain[generation-1]["model"]
    directory = Path(selected["run"])
    if _verified_run(directory, manifest) != selected:
        raise ValueError("checkpoint failed lineage verification")
    tokenizer = ByteBPETokenizer.load(directory / "tokenizer.json")
    model = VelveteenLM(ModelConfig.from_dict(manifest["architecture"]))
    load_checkpoint(directory, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    model.eval()
    report = {"generation": generation, "model": manifest["model_id"], "weight_hash": manifest["weight_hash"],
              "tokenizer": tokenizer.tokenizer_id, "input_tokens": manifest["education"]["tokens"],
              "correct_by_metric": measure(model, tokenizer, 6), "literature": {}}
    for path, digest in ((alice, ALICE), (wizard, WIZARD)):
        data = load_prepared_dataset(path)
        if data.manifest["dataset_id"] != digest:
            raise ValueError("use the original pinned literary splits")
        scores = evaluate_next_token_loss(model, tokenizer, data.validation_documents, batch_size=4)
        report["literature"][data.manifest["source"]] = {"dataset_id": digest, **scores}
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("registry", "alice", "wizard", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--generation", type=int, required=True)
    run(**vars(parser.parse_args()))
