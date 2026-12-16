"""Offline discrete-event comparison. No network, conductor, training or approvals."""
from __future__ import annotations

import argparse
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np

EVIDENCE = Path(__file__).resolve().parents[2] / "evidence" / "growth-v1"
POPULATIONS = (10, 16, 32, 64, 100, 1_000, 10_000, 100_000, 1_000_000)
LOSS = (.1, .3, .5)
FANOUT = 3
LEASE = 15
STEPS = 12
PENDING = 4
INPUTS = STEPS * 2 * 128
MODES = ("legacy-eight", "late-admission", "early-admission")


def calibration():
    def read(name):
        return json.loads((EVIDENCE / f"{name}.json").read_text())

    counters = read("metrics")["last_local_counters"].values()
    steps = [v["seconds_per_step"] for v in counters if v.get("seconds_per_step")]
    transfers = [v["duration_seconds"] for v in counters if v["duration_seconds"]]
    payload, = {v["transferred_bytes"] for v in counters if v["transferred_bytes"]}
    events = read("nine-grants")["events"]
    grants = [round(event["seconds"] - events[i-1]["seconds"], 2) for i, event in enumerate(events)
              if event["event"] == "newcomer verified grant"]
    reviews = read("reviews")
    return {"compact_step_seconds": steps, "checkpoint_seconds": transfers,
            "compact_bytes": payload, "registration_grant_seconds": grants,
            "review_seconds_proxy": reviews["seconds"] / sum(len(c["signatures"]) for c in reviews["certificates"])}


def percentiles(values):
    if not len(values):
        return None
    return [round(float(x), 4) for x in np.percentile(values, [50, 95, 99])]


def enroll(n, calib, seed):
    """Separate cold enrollment burst with bounded queues and backoff. No training overlaps it."""
    rng = np.random.default_rng(seed)
    # Each pool uses four issuers with three endorsements. One unavailable may be replaced
    # by its fourth member. Above 64 waiting clients, defer applicants to the next batch.
    pools = min(16, math.ceil(n / 64))
    lanes = np.zeros(pools)
    arrivals = []
    left, outages = n, 0
    while left:
        width = min(64, math.ceil(left / pools))
        k = min(width * pools, left)
        durations = rng.choice(calib["registration_grant_seconds"], size=(width, pools, 4))
        unavailable = rng.random((width, pools)) < .1
        outages += int(unavailable.ravel()[:k].sum())
        durations[:, :, 0] += unavailable * 60
        # The third response closes the approval. Wait for all four issuers
        # to become available before admitting a second application per pool.
        durations.sort(axis=2)
        waves = durations[:, :, -1].cumsum(axis=0) + lanes
        arrivals.append((waves - durations[:, :, -1] + durations[:, :, 2]).ravel()[:k])
        lanes = waves[-1]
        left -= k
    latency = np.concatenate(arrivals)
    return dict(pools=pools, queue_limit=64, deferred=max(0, n-64*pools), issuer_outages=outages,
                latency_s=percentiles(latency), grants_per_hour=round(n*3600/float(latency.max()), 2))


def population(n, loss, calib, seed):
    """Common random numbers for the three conditions. One training window per participant."""
    rng = np.random.default_rng(seed)
    depth = max(1, math.ceil(math.log(max(1, n / 16), 16)))
    churn = rng.random(n) < loss
    missed = rng.random(n) < .02
    partition = rng.random(n) < .04
    interrupted = rng.random(n) < .03
    slow = rng.choice(calib["compact_step_seconds"], size=n)
    speed = rng.choice([.25, 1., 2.], size=n, p=[.2, .6, .2])
    transfer = rng.choice(calib["checkpoint_seconds"], size=n) / speed
    discovery = rng.exponential(.15, n) + depth * .15 + 5 * missed
    age = discovery + rng.exponential(.25, n)
    cpu = slow * STEPS
    # Signaling, CPU, payload to two different reviewers and interruption/retry delay.
    duration = cpu + 2 * transfer + 60 * partition + 30 * interrupted
    return dict(depth=depth, dropped=churn, missed=missed, transfer=transfer, discovery=discovery,
                start=age, duration=duration, cpu=cpu, bad=rng.random(n) < .01, duplicate=rng.random(n) < .005)


def review(ready, good, jobs, calib, seed, *, legacy):
    """FCFS reviewer queues with panel-specific availability and dependent tree events."""
    rng = np.random.default_rng(seed)
    size = 2 if legacy else jobs
    free = np.zeros(size)
    # A pause can delay a work quorum. No substitute quorum is ever created.
    unavailable = rng.random(size) < .1
    free[unavailable] = 30
    cpu = 0.
    costs = calib["review_seconds_proxy"]
    transfer = float(np.median(calib["checkpoint_seconds"]))
    merges = failures = edges = 0
    nodes = []
    finish_times = []

    def dispatch(when, service, *, final=False):
        nonlocal cpu
        width = 4 if final and not legacy else 2
        panel = rng.choice(size, size=width, replace=False)
        finish = np.maximum(when, free[panel]) + service
        free[panel] = finish
        cpu += service * width
        return float(np.sort(finish)[2 if width == 4 else 1])

    # Preserve the admitted slot order. Empty slots still wait for lease expiry.
    # A negative finish time denotes an exclusion, so it consumes no numerical gate.
    width = 8 if legacy else FANOUT
    for i in range(0, len(ready), width):
        segment = slice(i, i + width)
        chunk = ready[segment]
        nodes.append((float(np.abs(chunk).max()), i, int((chunk > 0).sum())))
    for arrival, i, count in sorted(nodes):
        complete = dispatch(arrival, costs * count + .2)
        finish_times.append((i, complete))
    levels = 0
    times = [t for _, t in sorted(finish_times)]
    while len(times) > 1:
        levels += 1
        parents = []
        for i in range(0, len(times), FANOUT):
            children = times[i:i+FANOUT]
            # One failed provider can be retried from its independently verified replica.
            failed = int(rng.random() < .05)
            failures += failed
            edges += len(children)
            parents.append((max(children) + 2*len(children)*transfer + 15*failed, i, len(children)))
        times = [t for _, t in sorted((i, dispatch(arrived, .2 * count)) for arrived, i, count in sorted(parents))]
        merges += len(times)
    final = dispatch(times[0] + (0 if legacy else 2*transfer), costs, final=True) if good >= 2 else None
    return dict(finality_s=None if final is None else round(final, 4), groups=len(nodes),
                reviewer_cpu_s=round(cpu, 4), reviewer_outages=int(unavailable.sum()),
                aggregator_retries=failures, intermediate_edges=edges, levels=levels, reductions=merges,
                last_review_s=round(float(free.max()), 4))


def trial(p, mode, calib, seed):
    n = len(p["cpu"])
    legacy, early = mode == MODES[0], mode == MODES[2]
    if legacy and n + 3 > 10_000:
        return {"blocked": "global profile guard", "incorporated": 0}
    staff = 2 if legacy else min(128, max(4, 2 * math.ceil(n/16)))
    capacity = 8 if legacy else PENDING * (staff // 2) * FANOUT
    # The benchmark samples an already shuffled admission order. Each participant has one chance.
    primary = min(n, capacity) if early else n
    lease = 120 if legacy else LEASE
    active = ~p["dropped"][:primary]
    start = p["start"][:primary].copy()
    duration = p["duration"][:primary]
    late = duration >= lease
    done = active & ~late
    sampled = np.flatnonzero(done)
    ready = start[sampled] + duration[sampled]
    indices = sampled[ready.argsort(kind="stable")[:capacity]]
    admitted = list(map(int, indices))
    arrived = start[indices] + duration[indices]
    if early:
        scheduled = -(start + lease)
        scheduled[indices] = arrived
    else:
        scheduled = arrived
    # Early deferral leaves eligible standbys for abandoned jobs. Lease changes wait
    # for the original deadline, never consume two contributions from the same owner.
    assignments = []
    reserve = np.array([], dtype=int)
    if early:
        vacancies = np.flatnonzero(~done)
        reserve = np.flatnonzero(~p["dropped"][primary:])[:len(vacancies)] + primary
        for abandoned, holder in zip(vacancies, reserve):
            begin = max(start[abandoned] + lease, p["start"][holder]) + .3
            if p["duration"][holder] < lease:
                assignments.append(begin - start[abandoned])
                admitted.append(int(holder))
                scheduled[abandoned] = begin + p["duration"][holder]
            else:
                scheduled[abandoned] = -(begin + lease)
    selected = np.array(admitted, dtype=int)
    invalid = p["bad"][selected] | p["duplicate"][selected]
    eligible = selected[~invalid]
    incorporated = len(eligible) if len(eligible) >= 2 else 0
    stats = review(scheduled, incorporated, staff, calib, seed, legacy=legacy)
    final = stats["finality_s"]
    offered = len(sampled) + len(assignments)
    signed = len(selected)
    training_cpu = float(p["cpu"][:primary][active].sum() + p["cpu"][reserve].sum())
    wasted = training_cpu - (float(p["cpu"][eligible].sum()) if incorporated else 0)
    # Transfers counted twice for two reviewers. Intermediate sums are double precision.
    payloads = (2 * offered + 4 * stats["intermediate_edges"] + (8 if final and not legacy else 0))
    transfers = payloads * calib["compact_bytes"]
    online = n - int(p["dropped"].sum())
    reads = (n if legacy else p["depth"]) * online + int(p["missed"].sum()) + signed * 2
    writes = online + offered + 2 * (stats["groups"] + stats["reductions"]) + (staff if legacy and final else 4 if final else 0)
    total_bytes = transfers + (reads + writes) * 1024
    hours = final / 3600 if final else None
    # Compare one-shot binary inclusion across available participants. This is
    # not a long-term fairness measure, and idle workers do not disappear.
    fraction = incorporated / online if online else 0
    busy = active & (duration < lease)
    boundaries = np.concatenate((start[busy], start[busy] + p["cpu"][:primary][busy]))
    signs = np.concatenate((np.ones(int(busy.sum()), dtype=np.int32), -np.ones(int(busy.sum()), dtype=np.int32)))
    peak = int(signs[boundaries.argsort(kind="stable")].cumsum().max(initial=0))
    return dict(**stats, workers=n, reviewers=staff, pending_limit=capacity, deferred=n-primary,
                disconnected=n-online, active_primaries=int(active.sum()), peak_overlapping_on_time=peak,
                stale=int((active & late).sum() + len(reserve) - len(assignments)),
                reassigned=len(assignments), reassignment_s=percentiles(assignments), offered=offered,
                skipped_after_work=offered-signed, invalid_or_duplicate=int(invalid.sum()),
                duplicate=int(p["duplicate"][selected].sum()), incorporated=incorporated,
                jain_online=round(fraction, 7), assignment_s=percentiles(start[active]),
                contributions_per_hour=round(incorporated/hours, 2) if hours else 0,
                approved_inputs_per_hour=round(incorporated*INPUTS/hours, 2) if hours else 0,
                reviewed_per_hour=round(signed/hours, 2) if hours else 0,
                reductions_per_hour=round(stats["reductions"]/hours, 2) if hours else 0,
                training_cpu_s=round(training_cpu, 3), wasted_cpu_s=round(wasted, 3),
                reviewer_utilization=round(stats["reviewer_cpu_s"] / (staff * stats["last_review_s"]), 4)
                if stats["last_review_s"] else 0,
                payload_bytes=transfers, bytes_per_worker=round(total_bytes/n),
                reads_per_worker=round(reads/n, 3), writes_per_worker=round(writes/n, 3),
                checkpoint_s=percentiles(p["transfer"] * (1 + p["missed"])),
                pending_work_peak=primary if early else min(offered, capacity),
                review_per_worker_hour=round(incorporated / staff / hours, 3) if hours else 0,
                completed_work_fraction=round(incorporated/max(1, int(active.sum())+len(reserve)), 6),
                reserved_standbys=len(reserve), fresh_standbys=max(0, n-primary-len(reserve)),
                retained_checkpoint_bytes_per_replica=3*calib["compact_bytes"],
                idle_online_without_work=online-int(active.sum())-len(reserve))


def scenario(n, loss, calib, seed=229):
    seed += n
    p = population(n, loss, calib, seed)
    return dict(population=n, loss=loss, shard_depth=p["depth"], discovery_s=percentiles(p["discovery"]),
                **{mode: trial(p, mode, calib, seed+1) for mode in MODES})


def benchmark():
    calib = calibration()
    runs = []
    for n in POPULATIONS:
        runs.append({"participants": n, "cold_enrollment": enroll(n, calib, n+229),
                     "paired": [scenario(n, loss, calib) for loss in LOSS]})
    return {"scope": "synthetic discrete events only, no trained weights or network activity",
            "seed": 229, "calibration": calib, "populations": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a new output file")
    wall, cpu = time.monotonic(), time.process_time()
    report = benchmark()
    report["execution"] = {"wall_s": round(time.monotonic()-wall, 3), "cpu_s": round(time.process_time()-cpu, 3),
        "peak_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss /
                           (1024**2 if sys.platform == "darwin" else 1024), 2)}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
