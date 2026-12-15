"""Reproduce the compact Linux trial from public lessons and disposable keys.

The original signing keys are unnecessary. Recreated updates have new timestamps
and IDs. Their tensor contents must match the signed V8 update digests exactly.
"""
import json
import tempfile
from pathlib import Path

import torch

from run_dynamic_contributors import REPO_ROOT, dataset
from verify_contributor_evidence import require, verify_record
from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig, TrainingConfig
from velveteen.dataset import canonical_json, load_prepared_dataset, sha256_bytes
from velveteen.federation import aggregate_contributions, create_contribution
from velveteen.generations import model_identity
from velveteen.identity import agent_id_from_public_key, create_identity, verify_signature
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer


def verify_bundles(bundles, approved):
    authors = {}
    for signed in bundles:
        body = dict(signed)
        signature = body.pop("signature")
        cid = body.pop("contribution_id")
        public = bytes.fromhex(body["public_key"])
        verify_signature(public, bytes.fromhex(signature), canonical_json(body))
        require(cid == "sha256:" + sha256_bytes(canonical_json({"manifest": body, "signature": signature})),
                "invalid signed update ID")
        agent = agent_id_from_public_key(public)
        require(agent == body["agent_id"] and body["parent_checkpoint_id"] == approved["parent_model_id"],
                "wrong identity or parent")
        label = body["dataset_source"].removeprefix("Original harbour lesson fixture: ").removesuffix("-lessons")
        authors[label] = signed
    require(len(bundles) == len(authors) == 4 and {a["agent_id"]: a["contribution_id"] for a in bundles}
            == {r["agent_id"]: r["contribution_id"] for r in approved["contributors"]}, "unexpected V8 update set")
    return authors


def replay(root, report):
    chain = report["generations"]
    require(len(chain) == 8, "expected eight trained generations")
    authors = verify_bundles(report["bundles"], chain[-1]["manifest"])
    labels = {"first-validator", "second-validator", "first-contributor", "second-contributor"}
    require(set(authors) == labels == set(report["activated"]), "missing trial participant")
    members = {authors[name]["agent_id"] for name in labels if name.endswith("-validator")}
    torch.manual_seed(51)
    base = root / "seed"
    tokenizer = ByteBPETokenizer.train(["Harbour navigation and ship logs"], vocab_size=280)
    tokenizer.save(base / "tokenizer.json")
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=16, d_model=32, n_layers=1, n_heads=2)
    model = VelveteenLM(config)
    training = {name: dataset(root, name + "-lessons") for name in sorted(labels)}
    holdout = dataset(root, "evaluation")
    data_id = load_prepared_dataset(training["first-validator"]).manifest["dataset_id"]
    save_checkpoint(base, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, config, {},
                    tokenizer.tokenizer_id, data_id, data_id, {}, [])
    parent = model_identity(base)["model_id"]
    keys = {name: root / (name + ".key") for name in sorted(labels)}
    temporary_ids = {name: create_identity(key)["agent_id"] for name, key in keys.items()}
    training_config = TrainingConfig(steps=5, batch_size=2, num_threads=1, eval_interval=5, eval_batches=1)
    for number, record in enumerate(chain, 1):
        manifest = record["manifest"]
        selected = verify_record(record, members, number, parent)
        names = {name for name, author in authors.items() if author["agent_id"] in selected}
        expected = {"first-validator", "second-validator"}
        if number >= 4:
            expected.add("first-contributor")
        if number in (5, 8):
            expected.add("second-contributor")
        require(len(names) == len(selected) and names == expected, "unexpected round participants")
        bundles = {}
        for name in sorted(names):
            folder = root / f"update-{number}-{name}"
            create_contribution(base_run=base, dataset_dir=training[name], identity_path=keys[name],
                                output_dir=folder, training_config=training_config, agent_name=name, network_parent_id=parent)
            if number == 8:
                require(sha256_bytes((folder / "update.safetensors").read_bytes()) == authors[name]["delta_sha256"],
                        f"V8 update bytes differ for {name}")
            bundles[name] = folder

        def aggregate(target, included):
            aggregate_contributions(base_run=base, contribution_dirs=[bundles[name] for name in sorted(included)],
                                    trusted_agent_ids={temporary_ids[name] for name in included},
                                    evaluation_dataset_dir=holdout, output_dir=target, max_regression=0,
                                    network_parent_id=parent)
            return model_identity(target, parent)

        target = root / f"V{number}"
        result = aggregate(target, names)
        require(result["model_id"] == manifest["model_id"] and result["weight_hash"] == manifest["weight_hash"],
                f"reconstructed weights differ at V{number}")
        print(f"V{number} verified", result["weight_hash"], flush=True)
        if number in (4, 8):
            omitted = "first-contributor" if number == 4 else "second-contributor"
            without = aggregate(root / f"counterfactual-{number}", names - {omitted})["weight_hash"]
            require(without != result["weight_hash"], f"no measurable effect from {omitted}")
            if number == 4:
                early = json.loads((REPO_ROOT / "evidence/late-join-v4-linux.json").read_bytes())
                require(early["manifest"] == manifest and early["without_only_this_contributor"] == without,
                        "independent V4 counterfactual differs")
            else:
                require(report["without_returning_contributor"] == without, "V8 counterfactual differs")
            print(f"V{number} without {omitted}", without, flush=True)
        parent, base = result["model_id"], target
    require(set(report["activated"].values()) == {result["weight_hash"]}, "V8 activation mismatch")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        replay(Path(folder), json.loads((REPO_ROOT / "evidence/compact-replay-linux.json").read_bytes()))
