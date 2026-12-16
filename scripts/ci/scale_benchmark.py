"""Local-only synthetic history verification and population model. No conductors or HTTP."""
import argparse
import json
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from velveteen import education as ed, enrollment as en
from velveteen.dataset import canonical_json
from velveteen.generations import sign_approval
from velveteen.identity import create_identity
from velveteen.synchronization import SyncPolicy, LineagePoll, IDENTITY_FIELDS, _model_id, DYNAMIC_POLICY

ROOT = Path(__file__).resolve().parents[2]


class EmptyIndex:
    def __init__(self):
        self.parents = self.pages = 0

    def generation_page(self, parents, follow):
        self.pages += 1
        self.parents += len(parents)
        return dict.fromkeys(parents, [])


def history(depth, root):
    fixture = json.loads((ROOT/"evidence/continuous-education-v1/network.json").read_text())["policy"]
    keys = [root/f"validator-{i}" for i in range(2)]
    members = sorted(create_identity(k)["agent_id"] for k in keys)
    fixture.update(members=members, education_policy=ed.policy_for(members))
    old = SyncPolicy.parse(fixture)
    body = en.proposal(old, old.seed, [create_identity(root/"issuer")["agent_id"]])
    policy = en.upgrade(old, body, [en.endorse(old, old.seed, body, k) for k in keys])
    parent = policy.seed
    losses = [{"dataset_id": d, "parent_loss": 2., "candidate_loss": 1.} for d in policy.evaluation_datasets]
    size = 0
    chain = []
    start = time.monotonic()
    for g in range(1, depth+1):
        m = {k: parent[k] for k in IDENTITY_FIELDS}
        ids = {a: en.digest(["fixture", g, a]) for a in members}
        m.update(parent_model_id=parent["model_id"], generation=g, policy=DYNAMIC_POLICY,
                 round_policy=policy.rounds.export(), evaluation_dataset_ids=list(policy.evaluation_datasets),
                 aggregation="uniform-mean-model-delta-v1",
                 contributors=[{"agent_id": a, "contribution_id": c} for a,c in ids.items()])
        m["model_id"] = _model_id(m)
        m["education"] = ed.advance(policy.education, parent, dict.fromkeys(members, 8), [0,0], [0,0],
                                    leases=dict.fromkeys(members, "validator"))
        row = {"manifest": m, "approvals": [sign_approval(m, key, losses, dict.fromkeys(ids.values(), losses))
                                             for key in keys]}
        size += len(canonical_json(row))+1
        chain.append(row)
        parent = m
    built = time.monotonic()-start
    poll = LineagePoll(policy)
    timings = []
    for mode in ("full", "unchanged"):
        index = EmptyIndex()
        start = time.monotonic()
        result = poll.discover(index, chain)
        assert result == chain and result[-1]["manifest"]["generation"] == depth
        timings.append({"mode": mode, "seconds": time.monotonic()-start,
                        "parents_requested": index.parents, "page_calls": index.pages})
    return {"synthetic_signed_generation": depth, "real_training": False, "encoded_bytes": size,
            "build_seconds": built, "empty_index_replay": timings,
            "projected_metadata_bytes": {str(n): round(size*n/depth) for n in (100000,1000000)}}


def simulate(count, loss, seed):
    # Synthetic one-window workload. Histogram in milliseconds bounds memory at every scale.
    rng = np.random.default_rng(seed)
    totals = np.zeros(24, dtype=np.int64)
    hist = np.zeros(600001, dtype=np.int64)
    dropped = late = duplicate = rejected = eligible = 0
    messages = traffic = 0
    for start in range(0, count, 10000):
        n = min(count-start, 10000)
        offline = rng.random(n) < loss
        partition = rng.random(n) < .04
        bandwidth = rng.choice([.5, 2., 8.], size=n, p=[.2,.6,.2])
        slow = rng.choice([8., 28., 90.], size=n, p=[.35,.5,.15])
        delay = rng.exponential(.15, n) + 60*partition
        unavailable = rng.random(n) < .03
        duration = slow + 20/bandwidth + delay + 30*unavailable
        stale = (~offline) & (duration > 120)
        invalid = (~offline) & ~stale & (rng.random(n) < .01)
        repeat = (~offline) & ~stale & ~invalid & (rng.random(n) < .005)
        ok = ~offline & ~stale & ~invalid & ~repeat
        k = int(ok.sum())
        eligible += k
        dropped += int(offline.sum())
        late += int(stale.sum())
        rejected += int(invalid.sum())
        duplicate += int(repeat.sum())
        totals += np.bincount(rng.integers(24, size=k), minlength=24)
        np.add.at(hist, np.minimum((duration[ok]*1000).astype(int),600000), 1)
        messages += int((~offline).sum())*6 + k*80
        traffic += int((~offline).sum())*2048 + k*20*1024**2
    cumulative = hist.cumsum()
    percentiles = [float(np.searchsorted(cumulative, np.ceil(eligible*p)))/1000 for p in (.5,.95,.99)]
    return {"participants": count, "disconnect_probability": loss, "disconnected": dropped,
            "eligible_offers": eligible, "stale": late, "invalid": rejected, "duplicate": duplicate,
            "round_capacity_excess": max(0,eligible-8), "projected_double_validation_seconds": eligible*2,
            "independent_completion_s_p50_p95_p99": percentiles, "offered_messages": messages,
            "offered_bytes": traffic, "offered_bytes_per_participant": traffic/count,
            "uniform_lane_jain_index": eligible**2/(24*float(totals@totals)) if eligible else None,
            "first_constraint": "collection capacity" if eligible>8 else "availability and deadline"}


def main(path, depth):
    started, cpu = time.monotonic(), time.process_time()
    if path.exists() or not 1 <= depth <= 10000:
        raise ValueError("use a new report and at most 10,000 synthetic certificates")
    with tempfile.TemporaryDirectory() as tmp:
        report = {"history": history(depth, Path(tmp)), "population_model": []}
    print(report["history"], flush=True)
    for count in (10,100,1000,10000,100000,1000000):
        for loss in (.1,.3,.5):
            report["population_model"].append(simulate(count, loss, 17+count))
    report.update(wall_seconds=time.monotonic()-started, cpu_seconds=time.process_time()-cpu,
                  peak_process_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                  (1024**2 if sys.platform=="darwin" else 1024))
    with path.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--depth", type=int, default=10000)
    args = cli.parse_args()
    main(args.output, args.depth)
