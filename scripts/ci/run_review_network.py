"""Shadow committee drill. Reviewers independently score a fixed local test fixture."""
import argparse
import json
from pathlib import Path
import secrets
import socket
import time

import torch

from run_dynamic_contributors import Node, wait
from velveteen import committees as cm, coordination as hc
from velveteen.catalog import SPLITS
from velveteen.dataset import load_prepared_dataset
from velveteen.education import policy_for
from velveteen.enrollment import digest, signer
from velveteen.federation import evaluate_individual
from velveteen.generations import ActiveModelRegistry
from velveteen.identity import create_identity
from velveteen.synchronization import RoundPolicy, SyncPolicy


def run(root, port, seed, study):
    root.mkdir(exist_ok=False, parents=True, mode=0o700)
    for offset in range(10):
        with socket.socket() as test:
            test.bind(("127.0.0.1", port+offset))
    began = time.monotonic()
    torch.set_num_threads(1)
    # The full signed update, model and two holdouts are immutable lab inputs.
    # No participant publishes or reads another participant's working directory.
    source = list(SPLITS)[1]
    fixture = study/source
    manifest = json.loads((fixture/"manifest.json").read_text())
    cid = manifest["contribution_id"]
    holdouts = [study/"holdouts"/name for name in ("reading", "knowledge")]
    datasets = [load_prepared_dataset(path).manifest["dataset_id"] for path in holdouts]
    report = json.loads((study/"report.json").read_text())
    expected = report["individual"][source]["independent"]
    net = "shadow-review-" + secrets.token_hex(16)
    nodes = []
    try:
        for i in range(2):
            nodes.append(Node(root/f"validator-{i}", port+2*i, net))
        a, b = nodes
        members = {a.agent, b.agent}
        state = ActiveModelRegistry(root/"fixture.json").initialize(seed, members, datasets,
                    round_policy=RoundPolicy(), education_policy=policy_for(members))
        network = SyncPolicy.from_registry(state)
        parent = network.seed
        if parent["model_id"] != report["seed"] or parent["model_id"] != manifest["parent_checkpoint_id"]:
            raise ValueError("incompatible review fixture")
        keys = [root/f"reviewer-{i}.ed25519" for i in range(4)]
        eligible = sorted(create_identity(k)["agent_id"] for k in keys)
        assert manifest["agent_id"] not in eligible
        charter = {"version": cm.GOVERNANCE, "network": digest(network.export()), "eligible": eligible,
                   "size": 4, "quorum": 3, "faults": 1, "panels": 1, "start": 0, "end": 32}
        for validator in nodes:
            cm.publish_charter(validator.client, network, charter, validator.key)
        review, published, proofs = wait("both delegations", lambda: cm.discover(a.client, network), 480)
        assert charter == published
        print("Verified both Holochain delegations", flush=True)
        for i, key in enumerate(keys[:3]):
            # Independent sandboxes take turns on this host. The fourth member remains offline.
            reviewer = Node(root/f"reviewer-{i}", port+4+i*2, net, reserved=key)
            nodes.append(reviewer)
            def discover_authority():
                return cm.discover(reviewer.client, network)

            try:
                authorized, _, _ = wait("review authority", discover_authority, 120)
            except TimeoutError:
                # A sandbox can join before its native relay is reachable. Reconnect
                # that same cell once, preserving its key and all signing decisions.
                print("Reconnecting isolated reviewer", i+1, flush=True)
                reviewer.disconnect()
                reviewer.reconnect()
                authorized, _, _ = wait("review authority after reconnect", discover_authority, 360)
            losses = evaluate_individual(seed, fixture, parent["model_id"], holdouts,
                         manifest["agent_id"], cid, network.rounds.max_update_norm, network.rounds.min_improvement)
            cm.publish_review(reviewer.client, authorized, parent, cid, digest(losses), reviewer.key)
            assert losses == expected
            print("Reviewer", i+1, "recomputed and published", flush=True)
            if i < 2:
                body, _ = review.statement(parent, cid, digest(expected), candidate=False)
                def visible(observer):
                    for _, row in hc.records(observer.client, cm._address(body)):
                        if (row.get("review_v1") == body
                                and signer(row["signature"], cm.DOMAIN, body) == reviewer.agent):
                            return True
                    return False
                for observer in (a, b):
                    wait("review propagated", lambda: visible(observer), 480)
                assert cm.collect(a.client, review, parent, cid, digest(expected)) is None
                nodes.pop().close()
        ballot = wait("independent ballots", lambda: cm.collect(a.client, review, parent, cid, digest(expected)), 480)
        other = wait("second observer", lambda: cm.collect(b.client, review, parent, cid, digest(expected)), 480)
        assert other == ballot and len(ballot["missing"]) == 1
        evidence = {"scope": "Holochain charter and ballots, common immutable local test inputs",
                    "policy": network.export(), "charter": published, "delegations": proofs,
                    "certificates": [{"source": source, "measurements": expected, **ballot}],
                    "seconds": time.monotonic()-began}
        (root/"result.json").write_text(json.dumps(evidence, indent=2)+"\n")
        print("Both observers verified the same quorum", flush=True)
    finally:
        for node in reversed(nodes):
            node.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("root", "seed", "study"):
        cli.add_argument("--"+arg, required=True, type=lambda s: Path(s).resolve())
    cli.add_argument("--port", type=int, default=32700)
    run(**vars(cli.parse_args()))
