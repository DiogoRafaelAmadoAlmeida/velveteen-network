"""Rehearse the scheduling rules with synthetic workers, no models, network or learning credit."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

from velveteen import scheduling as s
from velveteen.enrollment import digest


def workload(loss, *, recover, rounds=128):
    # Pre-draw per (epoch, participant) so both policies see the same conditions.
    workers = [digest(["lease fixture", i]) for i in range(64)]
    rng = random.Random(305)
    counts, progress = Counter(), Counter()
    waiting = {}
    totals = Counter()
    delays = []
    longest_wait = 0
    for epoch in range(rounds):
        offers, offline, duration, failed_at, delay = {}, set(), {}, {}, {}
        for i, agent in enumerate(workers):
            # Private headroom, measured step seconds and bandwidth tiers. These
            # traces are hypothetical workload inputs, not hardware telemetry.
            throughput = (.05, .08, .26)[i % 3]
            headroom = rng.random() > .02
            budget = s.capacity(16, threads=1, seconds_per_step=throughput, lease_seconds=8,
                                memory_mib=512, storage_mib=256, payload_kib=98,
                                bandwidth_kib=(64, 128, 512)[i % 3], thermal_headroom=int(headroom),
                                availability=(.85, .95, .75)[i % 3])
            if budget:
                offers[agent] = budget
            if rng.random() < loss:
                offline.add(agent)
            duration[agent] = throughput * (4 if rng.random() < .08 else 1)
            failed_at[agent] = rng.random()
            delay[agent] = rng.randint(1, 3)
        start = epoch*30
        book = s.schedule(digest(["parent", epoch]), epoch, offers, start=start, lease_seconds=8,
                          group_size=3, batch=2, reserve=16,
                          waiting={a: age for a, age in waiting.items() if a in offers})
        totals["withheld_hot"] += len(workers) - len(offers)
        totals["assigned"] += len(book["assignments"])
        completed, seen = set(), set()
        slow = set()
        spent = 0.
        for a, task in book["assignments"].items():
            seconds = duration[a]*task["steps"]
            if a in offline:
                totals["disappeared"] += 1
                totals["wasted_cpu_s"] += seconds * failed_at[a]
                spent += seconds * failed_at[a]
            elif seconds + delay[a] >= 8:
                slow.add(task["id"])
                totals["late"] += 1
                totals["wasted_cpu_s"] += seconds
                spent += seconds
            else:
                s.claim(book, a, task["id"], 0, start + int(seconds) + delay[a])
                completed.add(a)
                seen.add(task["id"])
                spent += seconds
        if recover:
            now = start + 8 + (epoch % 3 + 1)
            book = s.reassign(book, now, completed, set(book["reserve"]) - offline)
            for a, task in book["assignments"].items():
                if not task["attempt"]:
                    continue
                totals["handovers"] += 1
                seconds = task["steps"] * duration[a]
                spent += seconds
                if seconds + delay[a] >= 8:
                    totals["wasted_cpu_s"] += seconds
                    continue
                s.claim(book, a, task["id"], 1, now + int(seconds) + delay[a])
                assert task["id"] not in seen and a not in completed
                if task["id"] in slow:
                    totals["overlapping_claims"] += 1
                completed.add(a)
                seen.add(task["id"])
                delays.append(now-start)
        assert len(completed) == len(seen)
        totals["completed"] += len(completed)
        totals["busy_s"] += spent
        counts.update(completed)
        for a in workers:
            progress[a] = 0 if a in completed else progress[a] + 1
        longest_wait = max(longest_wait, max(progress.values()))
        if recover:
            waiting = s.next_waiting(book, completed)
    delays.sort()
    return dict(loss=loss, policy="reserve-and-age" if recover else "no-takeover",
                workers=len(workers), windows=rounds, **{k: round(v, 3) for k, v in totals.items()},
                completions_after_handover=len(delays), longest_unserved_windows=longest_wait,
                completion_fraction=round(totals["completed"] / totals["assigned"], 5),
                jain=round(sum(counts.values())**2/(len(workers)*sum(v*v for v in counts.values())), 5),
                min_max_completed=[min(counts[a] for a in workers), max(counts.values())],
                reassignment_s=[delays[int(p*(len(delays)-1))] for p in (.5,.95,.99)] if delays else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new report")
    start = time.monotonic()
    report = {"scope": "simulated worker traces, real scheduling logic only", "seed": 305,
              "scenarios": [workload(loss, recover=recover) for loss in (.1,.3,.5) for recover in (False, True)],
              "wall_seconds": round(time.monotonic()-start, 3)}
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
