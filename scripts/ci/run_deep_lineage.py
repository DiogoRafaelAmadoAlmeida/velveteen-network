"""Bootstrap through 100 synthetic certificates and train a real V101 on three conductors."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import uuid

import torch

from run_dynamic_contributors import Node, dataset, wait
from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig
from velveteen.model import VelveteenLM
from velveteen.tokenizer import ByteBPETokenizer
from velveteen.dataset import canonical_json, load_prepared_dataset, sha256_bytes
from velveteen.generations import sign_approval
from velveteen.server import ModelRuntime
from velveteen.synchronization import DYNAMIC_POLICY, IDENTITY_FIELDS, RoundPolicy, SyncPolicy, _model_id


def synthetic_history(policy, keys, depth):
    history = []
    parent = policy.seed
    for generation in range(1, depth + 1):
        ids = {agent: "sha256:" + sha256_bytes(f"synthetic:{generation}:{agent}".encode())
               for agent in sorted(policy.members)}
        manifest = {key: parent[key] for key in IDENTITY_FIELDS}
        manifest.update(parent_model_id=parent["model_id"], generation=generation, policy=DYNAMIC_POLICY,
                        round_policy=policy.rounds.export(), evaluation_dataset_ids=list(policy.evaluation_datasets),
                        aggregation="uniform-mean-model-delta-v1",
                        contributors=[{"agent_id": agent, "contribution_id": cid} for agent, cid in ids.items()])
        manifest["model_id"] = _model_id(manifest)
        fixture = [{"dataset_id": d, "parent_loss": 2.0, "candidate_loss": 1.0} for d in policy.evaluation_datasets]
        approvals = [sign_approval(manifest, key, fixture, {cid: fixture for cid in ids.values()}) for key in keys]
        history.append({"manifest": manifest, "approvals": approvals})
        parent = manifest
    return history


def run(root, port, output):
    nodes = []
    network = "velveteen-disposable-deep-" + uuid.uuid4().hex
    try:
        for i, name in enumerate(("validator-a", "validator-b", "new-contributor")):
            nodes.append(Node(root / name, port + 2*i, network))
        a, b, outsider = nodes
        holdout = dataset(root, "evaluation")
        pinned = [load_prepared_dataset(holdout).manifest["dataset_id"]]
        # Isolate certificate depth from large-file throughput (tested by the native pair).
        # The model is a real Velveteen decoder and V101 uses the normal learner.
        torch.manual_seed(51)
        base = root / "synthetic-seed"
        tokenizer = ByteBPETokenizer.train(["Harbour navigation and ship logs"], vocab_size=280)
        tokenizer.save(base / "tokenizer.json")
        config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=16, d_model=32, n_layers=1, n_heads=2)
        model = VelveteenLM(config)
        seed_data = load_prepared_dataset(a.training).manifest["dataset_id"]
        save_checkpoint(base, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, config, {},
                        tokenizer.tokenizer_id, seed_data, seed_data, {}, [])
        states = [n.registry.initialize(base, {a.agent, b.agent}, pinned,
                                        round_policy=RoundPolicy(collection_seconds=60)) for n in (a, b)]
        policy = SyncPolicy.from_registry(states[0])
        history = synthetic_history(policy, [a.key, b.key], 100)

        def publish(index):
            node = nodes[index]
            for record in history:
                manifest = record["manifest"]
                envelope = {"manifest": manifest, "approval": record["approvals"][index]}
                node.client.call("publish-generation-vote", vote={"parent_model_id": manifest["parent_model_id"],
                                  "envelope_json": canonical_json(envelope).decode()})
            node.registry.install_verified(base, policy, history, states[index]["active"])
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(publish, (0, 1)))
        print("Published both signatures for each of 100 synthetic generations", flush=True)
        a.start(policy, 100, holdout)
        b.start(policy, 100, holdout)
        assert not outsider.registry.path.exists()
        outsider.start(policy, 0)
        downloaded = wait("empty participant synchronizes at V100", lambda: outsider.state(100))
        parent = downloaded["active"]
        assert parent["model_id"] == history[-1]["manifest"]["model_id"]
        assert all("run" not in e["model"] for e in downloaded["history"][:-1])
        ModelRuntime.load(Path(parent["run"])).generate("beacon", max_new_tokens=1, top_k=1, top_p=1,
                                                       temperature=1, seed=2)
        wait("real non-validator V100 publication", lambda: (outsider.path / "rounds" /
                                                             parent["model_id"][7:] / "published").exists())
        for node in (a, b):
            node.stop()
            node.start(policy, 101, holdout)
        activated = [wait("V101 approved and synchronized", lambda n=n: n.state(101)) for n in nodes]
        records = [s["history"][-1] for s in activated]
        manifest = records[0]["manifest"]
        assert all(r["manifest"] == manifest for r in records)
        assert outsider.agent in {row["agent_id"] for row in manifest["contributors"]}
        assert all(s["active"]["weight_hash"] == manifest["weight_hash"] for s in activated)
        assert manifest["weight_hash"] != parent["weight_hash"]
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_text(json.dumps({"synthetic_generations": 100, "genuinely_trained_generations": [101],
                     "parent_model_id": parent["model_id"], "contributor": outsider.agent,
                     "approved": {"manifest": manifest, "approvals": records[0]["approvals"]},
                     "activated": {n.agent: s["active"]["weight_hash"] for n, s in zip(nodes, activated)}}, indent=2))
        print("Empty participant verified V100, trained and activated V101", flush=True)
    finally:
        for node in reversed(nodes):
            node.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=19590)
    parser.add_argument("--output", type=Path, default=Path("artifacts/deep-lineage.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    directory = Path(tempfile.mkdtemp(prefix="velveteen-deep-"))
    print(f"Disposable network resources: {directory}", flush=True)
    run(directory, args.port, args.output)
