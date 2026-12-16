"""Shadow reviews of actual offline CPU deltas. There is no network activation path."""
import argparse
import json
import time
from pathlib import Path

import torch

from velveteen import committees as cm
from velveteen.catalog import SPLITS
from velveteen.dataset import load_prepared_dataset
from velveteen.education import policy_for
from velveteen.enrollment import digest
from velveteen.federation import evaluate_individual
from velveteen.generations import ActiveModelRegistry
from velveteen.identity import create_identity
from velveteen.synchronization import SyncPolicy, RoundPolicy


def run(seed, study, output):
    torch.set_num_threads(1)
    output.mkdir(exist_ok=False, parents=True, mode=0o700)
    started = time.monotonic()
    keys = [output/f"original-{i}.ed25519" for i in range(2)]
    members = {create_identity(k)["agent_id"] for k in keys}
    holdouts = [study/"holdouts"/name for name in ("reading", "knowledge")]
    state = ActiveModelRegistry(output/"original.json").initialize(seed, members,
            [load_prepared_dataset(p).manifest["dataset_id"] for p in holdouts],
            round_policy=RoundPolicy(), education_policy=policy_for(members))
    policy = SyncPolicy.from_registry(state)
    pool = {}
    for i in range(12):
        path = output/f"reviewer-{i}.ed25519"
        pool[create_identity(path)["agent_id"]] = path
    charter = {"version": cm.GOVERNANCE, "network": digest(policy.export()), "eligible": sorted(pool),
               "size": 4, "quorum": 3, "faults": 1, "panels": 4, "start": 0, "end": 32}
    approvals = [cm.authorize(policy, charter, k) for k in keys]
    review = cm.Review(policy, charter, approvals)
    certificates = []
    for source in SPLITS:
        bundle = study/source
        manifest = json.loads((bundle/"manifest.json").read_text())
        cid = manifest["contribution_id"]
        parent = policy.seed
        if manifest["agent_id"] in pool:
            raise ValueError("reviewer cannot evaluate own work")
        index = 1 + int(cid[7:],16) % charter["panels"]
        votes = []
        for agent in review.panel(parent, index)[:3]:
            # Each selected reviewer rebuilds the parent, verifies the full signed delta
            # and reruns the two gates. One unused member represents an outage.
            losses = evaluate_individual(seed, bundle, parent["model_id"], holdouts,
                        manifest["agent_id"], cid, policy.rounds.max_update_norm, policy.rounds.min_improvement)
            votes.append(review.ballot(parent, cid, digest(losses), pool[agent]))
        certificate = review.verify(parent, cid, digest(losses), votes)
        certificates.append({"source": source, "measurements": losses, **certificate})
    report = {"scope": "offline single-process repeated CPU reviews", "policy": policy.export(),
              "charter": charter, "delegations": approvals, "certificates": certificates,
              "seconds": time.monotonic()-started}
    (output/"reviews.json").write_text(json.dumps(report, indent=2)+"\n")
    print([c["statement"]["panel"] for c in certificates], report["seconds"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("seed", "study", "output"):
        cli.add_argument("--"+arg, required=True, type=Path)
    run(**vars(cli.parse_args()))
