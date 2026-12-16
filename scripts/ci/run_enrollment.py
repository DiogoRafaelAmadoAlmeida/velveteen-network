"""Isolated real-conductor drill, never a load generator. Use a fresh output directory."""
import argparse
import json
import secrets
import socket
import time
from pathlib import Path

import torch

from run_education import Node, wait, request, start, stop_training, prepare
from velveteen import enrollment as en, coordination as hc
from velveteen.catalog import SPLITS
from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import load_prepared_dataset
from velveteen.education import assignment, policy_for
from velveteen.generations import ActiveModelRegistry
from velveteen.model import VelveteenLM
from velveteen.synchronization import RoundPolicy, SyncPolicy
from velveteen.tokenizer import ByteBPETokenizer


def receipt(root, report):
    parent, final = [row["manifest"] for row in report["certificates"][-2:]]
    late = report["late"]
    policy = SyncPolicy.parse(report["policy"])
    windows = final["education"]["windows"][late]
    plan = assignment(policy.education, parent, late, windows//2, 2, lease=final["education"]["leases"][late])
    folder = root/"late"/"rounds"/parent["model_id"][7:]
    lesson = json.loads((folder/"lesson.json").read_text())
    key = plan["reader"]
    target = root/"late"/"material"/("alice" if key == "pg-alice-11" else key)
    acquisition = json.loads((target/"acquisition.json").read_text())
    if acquisition["status"] != "downloaded":
        raise ValueError("the late participant must acquire the assigned text")
    return {"reader": key, "dataset": lesson["dataset"], "processed": lesson["processed"],
            "acquisition": acquisition}


def run(root, alice, readers, port):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for offset in (*range(12), *range(20, 25)):
        with socket.socket() as test:
            test.bind(("127.0.0.1", port + offset))
    for k in SPLITS:
        if load_prepared_dataset(alice if k == "pg-alice-11" else readers/k).manifest["dataset_id"] != SPLITS[k]:
            raise ValueError("use the pinned prepared splits")
    torch.set_num_threads(1)
    torch.manual_seed(93)
    seed = root/"test-seed"
    tokenizer = ByteBPETokenizer.train(["Harbour tales"], vocab_size=280, chat_format=True)
    tokenizer.save(seed/"tokenizer.json")
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=128, d_model=32, n_layers=1, n_heads=2)
    model = VelveteenLM(config)
    evaluation = prepare(root/"evaluation")
    datasets = [load_prepared_dataset(p).manifest["dataset_id"] for p in evaluation]
    fixture = en.digest("disposable random initialization")
    save_checkpoint(seed, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, config, {},
                    tokenizer.tokenizer_id, fixture, fixture, {}, [])
    network = "enrollment-" + secrets.token_hex(16)
    registrar = None
    nodes, events = [], []
    began = time.monotonic()

    def event(message):
        events.append({"seconds": round(time.monotonic()-began, 2), "event": message})
        print(events[-1], flush=True)

    def add(name):
        node = Node(root/name, port+2*len(nodes), network)
        nodes.append(node)
        event(name+" bound")
        return node

    def launch(n, generation, *, fresh=False):
        material = n.path/"material"
        material.mkdir(exist_ok=True)
        if not fresh:
            for k in list(SPLITS)[1:]:
                if not (material/k).exists():
                    (material/k).symlink_to(readers/k, target_is_directory=True)
        local_policy = wait("verified policy", lambda: hc.discover(n.client, pin), 300)
        if n.agent not in members:
            hc.apply(n.client, local_policy.education, n.key, generation)
            applications = wait("public application", lambda: hc.pending(registrar.client, policy.education,
                                registrar.key, generation, int(n.agent[7],16)).get(n.agent), 300)
            hc.grant(registrar.client, policy.education, registrar.key, generation, applications["body"]["agent"])
            wait("membership proof", lambda: en.fetch(n.client, local_policy.education, n.agent, generation), 300)
        start(n, local_policy, evaluation, None if fresh else alice, port+20+nodes.index(n))

    def enable(n):
        assert request(n, {"confirm_share": True})["enabled"]
        event(n.path.name+" dashboard start")

    def complete(g):
        wait(f"V{g}", lambda: all(n.state(g) for n in nodes), 1500)
        rows = [n.registry.read()["history"][g-1] for n in nodes]
        assert all(r["manifest"] == rows[0]["manifest"] for r in rows)
        event(f"identical V{g} certificates")
        return rows[0]["manifest"]

    try:
        a, b, c = [add(name) for name in ("validator-a", "validator-b", "contributor")]
        members = {a.agent, b.agent}
        rounds = RoundPolicy(collection_seconds=30, max_contributors=4)
        legacy = ActiveModelRegistry(root/"original.json").initialize(seed, members, datasets,
                    round_policy=rounds, education_policy=policy_for(members))
        original = SyncPolicy.from_registry(legacy)
        registrar = Node(root/"issuer", port+10, network)
        pin = en.digest(original.export())
        for n in (a,b):
            body = en.proposal(original, original.seed, [registrar.agent], rate_seconds=3600)
            hc.endorse(n.client, original, original.seed, body, n.key)
        policy = wait("registered policy", lambda: hc.discover(registrar.client, pin), 300)
        for n in nodes:
            verified = wait("local policy", lambda: hc.discover(n.client, pin), 300)
            n.registry.initialize(seed, members, datasets, round_policy=rounds, education_policy=verified.education)
            launch(n, 0)
        for n in (c,a,b):
            enable(n)
        complete(1)
        parent = complete(2)
        b.stop()
        event("validator peer offline")
        d = add("late")
        assert d.agent not in str(policy.export())
        launch(d, 2, fresh=True)
        inherited = wait("late installation", lambda: d.state(2), 900)
        assert inherited["active"]["education"] == parent["education"]
        assert "run" not in inherited["history"][0]["model"]
        enable(d)
        wait("late publication", lambda: (d.path/"rounds"/parent["model_id"][7:]/"published").exists(), 600)
        event("late update published")
        launch(b, 2)
        assert b.control.job()["enabled"]
        final = complete(3)
        assert d.agent in final["education"]["windows"]
        for n in nodes:
            stop_training(n)
        e = add("second-newcomer")
        launch(e, 3)
        complete(3)
        assert all(not n.control.job()["enabled"] for n in nodes)
        assert all(n.registry.read()["active"]["education"] == final["education"] for n in nodes)
        assert all(n.registry.read()["active"]["weight_hash"] == final["weight_hash"] for n in nodes)
        chain = [{k: r[k] for k in ("manifest", "approvals")} for r in a.registry.read()["history"][:3]]
        policy.verify_chain(chain)
        event("five peers converged and stopped")
        report = {"fixture": "compact random CPU decoder", "policy": policy.export(), "events": events,
                  "certificates": chain, "late": d.agent, "second": e.agent,
                  "weights": {n.path.name: n.registry.read()["active"]["weight_hash"] for n in nodes}}
        report["late_lesson"] = receipt(root, report)
        (root/"result.json").write_text(json.dumps(report, indent=2)+"\n")
    finally:
        if registrar is not None:
            registrar.close()
        for n in reversed(nodes):
            if hasattr(n, "web"):
                n.web.shutdown()
                n.web.server_close()
            n.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("root", "alice", "readers"):
        parser.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--port", type=int, default=31460)
    run(**vars(parser.parse_args()))
