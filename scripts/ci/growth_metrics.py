"""Summarize disposable trial counters and exercise the real lane selector offline."""
import argparse
import json
from pathlib import Path
import random

from velveteen import education as ed
from velveteen.catalog import SPLITS
from velveteen.synchronization import SyncPolicy


def allocation(policy, loss, *, balanced, rounds=128):
    # Identical parent labels, selection, capacity and dropout in each paired condition.
    rng = random.Random(109)
    agents = [ed.digest(["synthetic worker", i]) for i in range(32)]
    lanes = len(SPLITS)*8
    offsets = {str(i): 0 for i in range(lanes)}
    waiting = {}
    recovered = []
    dropped = assigned = 0
    policy_id = ed.digest(policy)
    for generation in range(rounds):
        parent = {"model_id": ed.digest(["synthetic round", generation]), "education": {"cursors": offsets}}
        choices = rng.sample(agents, 8)
        ends, finishers, lost = {}, {}, {}
        for agent in choices:
            if balanced:
                lane = ed.lane(policy, parent, agent)
            else:
                value = ed.digest(["velveteen-assignment-v2", policy_id, parent["model_id"], agent])
                lane = int(value[7:15], 16) % lanes
            width = (4, 12, 24)[agents.index(agent) % 3]
            if rng.random() < loss:
                lost.setdefault(lane, agent)
                dropped += 1
                continue
            assigned += width
            ends[lane] = max(ends.get(lane, 0), width)
            finishers.setdefault(lane, agent)
        # A stall begins only when nobody completed work on that stream this round.
        for lane, agent in lost.items():
            if lane not in ends:
                waiting.setdefault(lane, (generation, agent))
        for lane, agent in finishers.items():
            if lane in waiting:
                first, previous = waiting.pop(lane)
                recovered.append((generation-first, previous != agent))
        # As in education.advance, co-located updates do not advance a cursor twice.
        for lane, width in ends.items():
            offsets[str(lane)] += width
    counts = list(offsets.values())
    overlap = assigned-sum(counts)
    delays = sorted(delta for delta, _ in recovered)
    return {"selector": "two choices" if balanced else "first choice", "disconnect_probability": loss,
            "worker_offers": rounds*8, "lost_offers": dropped, "completed_windows": assigned,
            "distinct_cursor_windows": sum(counts), "overlap_windows": overlap,
            "min_lane_offset": min(counts), "max_lane_offset": max(counts),
            "jain_index": sum(counts)**2/(lanes*sum(x*x for x in counts)),
            "revisited_stalled_lanes": len(recovered),
            "revisited_by_another_worker": sum(other for _, other in recovered),
            "still_waiting": len(waiting),
            "lower_median_rounds_to_revisit": delays[(len(delays)-1)//2] if delays else None}


def observations(root):
    trial = json.loads((root/"result.json").read_text())
    policy = SyncPolicy.parse(trial["policy"])
    final = policy.verify_chain(trial["certificates"])
    readings = {}
    for name in ("validator-a", "validator-b", "contributor", "late", "second-newcomer"):
        data = json.loads((root/name/"active.sync-status.json").read_text())
        if data["latest_generation"] != final["generation"]:
            raise ValueError("incomplete trial")
        readings[name] = {k: data[k] for k in ("duration_seconds", "storage_bytes", "transferred_bytes")}
        timing = root/name/"rounds"/"capacity.json"
        if timing.is_file():
            readings[name]["seconds_per_step"] = json.loads(timing.read_text())["seconds_per_step"]
    return {"model_id": final["model_id"], "last_local_counters": readings,
            "simulation_only": [allocation(policy.education, loss, balanced=paired)
                              for loss in (.1,.3,.5) for paired in (False, True)]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    args = cli.parse_args()
    result = observations(args.root)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2)+"\n")
