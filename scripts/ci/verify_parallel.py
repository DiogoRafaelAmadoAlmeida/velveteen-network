"""Offline replay of one disposable, single-host run_parallel.py report.

Signatures authenticate the lineage, losses, assignments, receipts and tensor
commitments. Timings, counters, Stop status and the flat reference comparison
are local process observations. This report contains no tensors or wire trace.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import re

from cryptography.exceptions import InvalidSignature

from velveteen import authority, education, enrollment as en, scheduling
from velveteen.checkpoint_sync import CHUNK_BYTES, HEX
from velveteen.dataset import canonical_json
from velveteen.federation import CONTRIBUTION_SCHEMA, MAX_CONTRIBUTION_BYTES
from velveteen.generations import _id
from velveteen.identity import agent_id_from_public_key, verify_signature
from velveteen.parallel_reduction import FANOUT, RULES, children, depth, slot, validate_losses, verify_manifest
from velveteen.synchronization import RoundPolicy, SyncPolicy

DEFAULT = Path(__file__).resolve().parents[2] / "evidence/parallel-v1/trial.json"
COUNTERS = ("control_reads", "control_writes", "control_bytes", "cache_bytes")
# scripts/language/education_material.py, in the order used by the numerical gates.
HOLDOUTS = (
    "sha256:9a94efc7a0574c8d417eba2892079df546f5d9c6397e7c94cf61eed60a07fb59",
    "sha256:5951951742bbbdd9ae181b507526c852d2ce98210de1a5ca8ed88e6874e1e51a",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(actual, expected, what):
    require(canonical_json(actual) == canonical_json(expected), "mismatch in " + what)


def number(n, *, integer=False, positive=False):
    require((type(n) is int or (not integer and type(n) is float))
            and math.isfinite(n) and 0 <= n < 2**63 and (n > 0 or not positive), "invalid observation")
    return n


def overlap(intervals):
    """Sweep half-open [first completed optimizer step, last completed step) intervals."""
    changes = []
    for first, last, group in intervals:
        require(number(first, integer=True) < number(last, integer=True), "invalid step interval")
        changes.extend(((first, 1, group), (last, -1, group)))
    active = Counter()
    peak = peak_groups = parallel = across = occupied = 0
    previous = min(t for t, _, _ in changes)
    for t, change, group in sorted(changes):
        dt = t - previous
        if dt and active:
            workers = active.total()
            peak, peak_groups = max(peak, workers), max(peak_groups, len(active))
            occupied += dt
            if workers > 1:
                parallel += dt
            if len(active) > 1:
                across += dt
        active[group] += change
        if not active[group]:
            del active[group]
        previous = t
    return dict(peak_workers=peak, peak_groups=peak_groups, occupied_ns=occupied,
                multiple_workers_ns=parallel, multiple_groups_ns=across)


def allocation(auth, parent, row, trainers):
    """Recreate the signed allocation, including the deliberate second-round dropout."""
    policy = auth.network.education
    spec, grants = row["spec"], row["grants"]
    book = scheduling.check(scheduling.restore(spec, []), parent, policy)
    replace = parent["generation"] == 1
    require(2 + int(replace) <= len(grants) <= 16 and grants.keys() <= trainers, "invalid cohort")
    expected = scheduling.schedule(parent["model_id"], parent["generation"], dict.fromkeys(grants, 12),
                start=spec["start"], group_size=3, lease_seconds=120 if replace else 480,
                batch=2, reserve=int(replace), cursors=education.progress(parent)["cursors"])
    same(spec, expected["spec"], "lab scheduling rules")
    for agent, proof in grants.items():
        en.verify(policy, agent, parent["generation"], proof)
    auth.verify(parent, "reduce", "allocation", en.digest(dict(spec=spec, events=[], grants=grants)),
                row["allocation"])
    if not replace:
        require(not {"events", "receipts", "replacement"}.intersection(row), "unscheduled handover")
        return book, None

    received = row["receipts"]
    interrupted = book["groups"][0][0]
    require(received.keys() == book["assignments"].keys() - {interrupted}, "missing original receipts")
    decision = dict(window=book["window"], events=row["events"], received=received)
    auth.verify(parent, "reduce", "replacement", en.digest(decision), row["replacement"])
    deadline = spec["start"] + spec["lease_seconds"]
    updated = scheduling.reassign(book, deadline, list(received), book["reserve"])
    same(scheduling.restore(spec, row["events"]), updated, "certified reassignment")
    task = book["assignments"][interrupted]
    successor, = book["reserve"]
    require(updated["assignments"][successor]["id"] == task["id"], "changed replacement work")
    return updated, (interrupted, successor, task["id"])


def verify_offer(network, parent, book, lease, agent, offer):
    """Open the signed update ID without requiring a private local model or dataset."""
    manifest, ref = offer["manifest"], offer["reference"]
    sig = manifest["signature"]
    unsigned = {k: v for k, v in manifest.items() if k not in ("signature", "contribution_id")}
    key = bytes.fromhex(manifest["public_key"])
    require(key.hex() == manifest["public_key"] and re.fullmatch("[0-9a-f]{128}", sig)
            and agent_id_from_public_key(key) == agent == manifest["agent_id"], "wrong signed update owner")
    verify_signature(key, bytes.fromhex(sig), canonical_json(unsigned))
    require(manifest["contribution_id"] == en.digest(dict(manifest=unsigned, signature=sig))
            and manifest["kind"] == "velveteen-model-delta"
            and manifest["schema_version"] == CONTRIBUTION_SCHEMA
            and manifest["architecture_version"] == parent["architecture"]["architecture_version"]
            and manifest["model_config_sha256"] == en.digest(parent["architecture"])[7:]
            and _id(manifest["local_checkpoint_id"])
            and number(manifest["delta_l2_norm"]) <= network.rounds.max_update_norm, "bad signed update")
    size, sha = manifest["delta_bytes"], manifest["delta_sha256"]
    require(number(size, integer=True, positive=True) <= MAX_CONTRIBUTION_BYTES and HEX.fullmatch(sha)
            and _id(ref["id"]) and set(offer) == {"manifest", "reference"}, "bad signed payload")
    same(ref, dict(id=ref["id"], bytes=size, sha256=sha), "payload reference")
    if size <= CHUNK_BYTES:
        inventory = dict(size=size, sha256=sha, chunks=[sha])
        require(ref["id"] == en.digest(["velveteen-artifact-v5", inventory]), "incorrect chunk reference")
    plan = scheduling.verify_assignment(book, parent, network.education, lease, manifest)
    # This is the signed creation time on a single host. Panel votes attest
    # actual receipt, which cannot independently be timed from this field.
    created = datetime.fromisoformat(manifest["created_utc"])
    require(created.tzinfo is not None, "missing UTC offset")
    scheduling.claim(book, agent, plan["assignment_id"], plan["attempt"], int(created.timestamp()))
    return plan


def verify_tree(auth, parent, row, book, reviews):
    """Bind all evidence to its certified position and reconstruct all educational counts."""
    network = auth.network
    groups, grants, offers = book["groups"], row["grants"], row["offers"]
    n = len(groups)
    require(type(row["reductions"]) is list and type(row["work"]) is list and len(row["work"]) == n
            and offers.keys() == book["assignments"].keys(), "missing leaf or malformed node list")
    nodes, plans, losses = {}, {}, []
    expected_reviews = {a: [] for a in reviews}
    queue = iter(row["reductions"])
    final = row["record"]["manifest"]
    validate_losses(network, final["losses"])
    for level in range(depth(n)+1):
        for index in range((n + FANOUT**level-1)//FANOUT**level):
            node = row["work"][index] if not level else next(queue, None)
            require(node is not None, "missing intermediate reduction")
            result, evidence = node["result"], node["evidence"]
            purpose = slot(level, index)
            auth.verify(parent, *purpose, en.digest(result), node["certificate"])
            if not level:
                group = sorted(groups[index])
                same([r["agent"] for r in evidence], group, "work group")
                for receipt in evidence:
                    a = receipt["agent"]
                    offer = offers[a]
                    manifest = offer["manifest"]
                    if a in row.get("receipts", {}):
                        require(en.digest(offer) == row["receipts"][a], "handover receipt mismatch")
                    plans[a] = verify_offer(network, parent, book, grants[a], a, offer)
                    same(receipt, dict(agent=a, id=manifest["contribution_id"], work=plans[a]["assignment_id"],
                         dataset=manifest["dataset_id"], lease=grants[a], losses=receipt["losses"]), "leaf evidence")
                    validate_losses(network, receipt["losses"])
                    same([r["parent_loss"] for r in receipt["losses"]],
                         [r["parent_loss"] for r in final["losses"]], "individual holdout baseline")
                    losses.append(receipt["losses"])
                summary = scheduling.summarize(book, parent, network.education, {a: grants[a] for a in group},
                                               first_group=index, stop_group=index+1)
            else:
                parts = [nodes[level-1, i] for i in children(n, level, index)]
                same(evidence, [en.digest(child) for child in parts], "ordered child commitments")
                summary = scheduling.merge_summaries([part["summary"] for part in parts])
            require(_id(result["tensors"]), "bad tensor commitment")
            same(result, dict(level=level, index=index, summary=summary, inputs=en.digest(evidence),
                              tensors=result["tensors"], policy=auth.policy), "node summary or evidence")
            nodes[level, index] = result
            for reviewer in auth.panel(parent, *purpose):
                expected_reviews[reviewer].append(dict(position=purpose[1], result=result, evidence=evidence))
    require(not list(queue) and len(plans) == len(offers)
            and len({offer["manifest"]["contribution_id"] for offer in offers.values()}) == len(offers),
            "extraneous reduction or duplicate contribution")
    same(reviews, expected_reviews, "assigned reviewer observations")
    same(final["root"], nodes[depth(n), 0], "final root")
    record = row["record"]
    tip = auth.accept(parent, final, record["certificate"], lambda p, m:
                      verify_manifest(auth, p, m, record["root_certificate"]))
    require(tip["weight_hash"] == row["reference"] and tip["weight_hash"] != parent["weight_hash"],
            "flat reference or weight change mismatch")
    if parent["generation"]:
        same([r["candidate_loss"] for r in parent["losses"]], [r["parent_loss"] for r in tip["losses"]],
             "previous holdout baseline")
    return tip, plans, losses


def latencies(values):
    """Report nearest-rank percentiles. Small trials have very few tail samples."""
    values = sorted(values)
    return {f"p{p}": values[math.ceil(p * len(values) / 100)-1] for p in (50, 95, 99)}


def observations(audit, rows, book, handover, tip, plans, losses):
    intervals, rss, cpu = [], [], []
    for a, row in rows.items():
        require((row["model"], row["weight_hash"]) == (tip["model_id"], tip["weight_hash"]),
                "installation does not match final certificate")
        if handover and a == handover[0]:
            require(row["interrupted"] is True and row["abandoned"] == handover[2], "wrong abandoned ID")
        else:
            require(not {"abandoned", "interrupted"}.intersection(row), "unexpected interruption")
        require(("reassignment_seconds" in row) == bool(handover and a == handover[1]),
                "unexpected replacement timing")
        if a not in plans:
            require(not {"contribution", "first_step_ns", "last_step_ns", "work_id"}.intersection(row),
                    "unassigned publication")
            continue
        task, plan = book["assignments"][a], plans[a]
        expected = dict(contribution=audit["offers"][a]["manifest"]["contribution_id"],
                        work_id=task["id"], step=task["steps"], group=str(task["group"]+1),
                        stream=plan["lane"], assigned_source=plan["reader"], attempt=plan["attempt"])
        same({k: row[k] for k in expected}, expected, "trainer claim")
        first, last = row["first_step_ns"], row["last_step_ns"]
        require(row["started"] + row["allocation_seconds"] <= first / 1e9 < last / 1e9 <= row["finalized"],
                "training outside the measured round")
        intervals.append((first, last, task["group"]))
        if row["rss"] is not None:
            rss.append(number(row["rss"]))
        cpu.append(number(row["cpu"]))
    timings = overlap(intervals)
    begin, end = min(r["started"] for r in rows.values()), max(r["installed"] for r in rows.values())
    duration = end-begin
    require(max(t for _, t, _ in intervals) <= min(r["finalized"] for r in rows.values()) * 1e9,
            "approval observed before incorporated training")
    e = tip["education"]
    deltas = sum(o["manifest"]["delta_bytes"] for o in audit["offers"].values())
    return dict(generation=tip["generation"], model=tip["model_id"], weight_hash=tip["weight_hash"],
        installed_actors=len(rows), authorized=len(audit["grants"]), incorporated=len(plans),
        group_tasks=list(map(len, book["groups"])), readers=dict(Counter(p["reader"] for p in plans.values())),
        reduction_nodes=len(audit["reductions"]), depth=tip["root"]["level"], signed_delta_bytes=deltas,
        final_signatures=len(audit["record"]["certificate"]["signatures"]), overlap=timings,
        reassignment_seconds=number(rows[handover[1]]["reassignment_seconds"]) if handover else None,
        reviewed_nodes=sum(len(r["reviewed"]) for r in rows.values()),
        max_sampled_rss_mib=max(rss, default=None), mean_sampled_cpu_percent=sum(cpu)/len(cpu),
        round_span_seconds=duration, allocation_seconds=latencies(r["allocation_seconds"] for r in rows.values()),
        finality_seconds=latencies(r["finalized"]-r["started"] for r in rows.values()),
        finality_to_install_seconds=latencies(r["installed"]-r["finalized"] for r in rows.values()),
        installation_seconds=latencies(r["install_seconds"] for r in rows.values()),
        approved_inputs=e["windows"] * tip["architecture"]["context_length"],
        cumulative_inputs=e["tokens"], studied_stage=e["studied"], next_stage=e["stage"],
        retention_before=e["before"], retention_after=e["after"],
        holdouts=[dict(**r, improvement=r["parent_loss"]-r["candidate_loss"],
                       best_individual=min(v[i]["candidate_loss"] for v in losses),
                       worst_individual=max(v[i]["candidate_loss"] for v in losses))
                  for i, r in enumerate(tip["losses"])])


def verify(report, *, pin=None, partial=False):
    """Allow an explicit complete prefix of an interrupted run, never missing quorum evidence."""
    delegation = report["delegation"]
    network = SyncPolicy.parse(delegation["network"])
    require(network.export()["schema"] == 4 and network.rounds == RoundPolicy()
            and network.evaluation_datasets == HOLDOUTS and network.education["generation"] == 0
            and network.education["legacy"] == education.policy_for(network.members)
            and "prefix_index_v1" not in network.education, "unexpected trial policy or holdouts")
    actual_pin = network.education["previous"]
    require(pin is None or pin == actual_pin, "different original policy pin")
    population = number(report["training_population"], integer=True)
    wall = number(report["seconds"], positive=True)
    actors = report["actors"]
    require(3 <= population <= 16 and report["environment"] in ("linux", "darwin")
            and all(re.fullmatch("[0-9a-f]{40}", report[k]) for k in ("commit", "setup_head")),
            "invalid trial metadata")
    audits = [name for name in actors if name in {"original-0", "original-1"}]
    require(len(audits) == 1, "expected exactly one reference auditor")
    observer = actors[audits[0]]
    rounds = len(observer["rounds"])
    late = int(rounds == 3)
    require(1 <= rounds <= 3 and population + late <= 16, "unsupported trial dimensions")
    roles = {audits[0]: "audit", **{f"review-{i}": "review" for i in range(4)},
             **{f"trainer-{i}": "train" for i in range(population+late)}}
    require({k: v["role"] for k, v in actors.items()} == roles
            and number(report["conductors"], integer=True) == len(actors)+1,
            "unexpected actors or conductors")
    reviewers = {a["agent"] for a in actors.values() if a["role"] == "review"}
    trainers = {a["agent"] for a in actors.values() if a["role"] == "train"}
    require(observer["agent"] == min(network.members) and len(reviewers) == 4
            and network.education["issuers"] == [actors["review-0"]["agent"]]
            and len(trainers) == population+late and not trainers.intersection(network.members | reviewers)
            and all(map(_id, trainers)) and len({number(v["pid"], integer=True, positive=True)
                    for v in actors.values()}) == len(actors), "overlapping or unauthorized actor roles")
    charter = authority.proposal(network, network.seed, reviewers, rules=RULES)
    same(delegation, dict(schema=5, network=network.export(), charter=charter,
                         endorsements=sorted(delegation["endorsements"])), "trial charter")
    auth = authority.Authority(network, charter, delegation["endorsements"], rules=RULES)
    by_round = [{} for _ in range(rounds)]
    costs = {}
    newcomer = actors.get(f"trainer-{population}")
    for name, actor in actors.items():
        first = 3 if actor is newcomer else 1
        require(("inherited" in actor) == (first == 3), "unexplained checkpoint inheritance")
        events = actor["rounds"]
        same([event["generation"] for event in events], list(range(first, rounds+1)), "actor history")
        previous_end = received = reads = writes = published = 0
        for event in events:
            require(previous_end <= number(event["started"])
                    <= event["started"] + number(event["allocation_seconds"])
                    <= number(event["finalized"]) <= number(event["installed"])
                    and number(event["install_seconds"]) <= event["installed"]-event["finalized"]
                    and received <= number(event["received"], integer=True)
                    and reads <= number(event["control_reads"], integer=True)
                    and writes <= number(event["control_writes"], integer=True) <= event["control_reads"]
                    and published <= number(event["published_control_bytes"], integer=True)
                    <= 16384*event["control_writes"]
                    and (actor["role"] == "review" or event["reviewed"] == []), "inconsistent measurements")
            previous_end, received = event["installed"], event["received"]
            reads, writes, published = event["control_reads"], event["control_writes"], event["published_control_bytes"]
            by_round[event["generation"]-1][actor["agent"]] = event
        require(previous_end - events[0]["started"] <= wall, "actor exceeds measured runtime")
        costs[name] = dict(received_artifact_bytes=received, through_install_control_reads=reads,
                           through_install_control_writes=writes, through_install_control_bytes=published)
        if not partial or {"seconds", *COUNTERS}.intersection(actor):
            require(previous_end-events[0]["started"] <= number(actor["seconds"]) <= wall, "bad actor duration")
            costs[name].update({k: number(actor[k], integer=True) for k in COUNTERS})
            require(actor["control_reads"] >= reads and actor["control_writes"] >= writes
                    and actor["control_bytes"] >= published and actor["control_reads"] >= actor["control_writes"] > 0
                    and actor["control_writes"] <= actor["control_bytes"] <= 16384*actor["control_writes"],
                    "impossible control channel counters")
        if actor["role"] == "train" and (not partial or "stopped" in actor):
            require(actor["stopped"] is True, "persistent Stop unconfirmed")
    summaries, parent = [], network.seed
    for rows in by_round:
        audit = rows[observer["agent"]]
        active = trainers.intersection(rows)
        book, handover = allocation(auth, parent, audit, active)
        reviews = {agent: rows[agent]["reviewed"] for agent in reviewers}
        tip, plans, losses = verify_tree(auth, parent, audit, book, reviews)
        if tip["generation"] == 3:
            inherited = newcomer["inherited"]
            require(newcomer["agent"] in plans and number(inherited["bytes"], integer=True, positive=True)
                    <= rows[newcomer["agent"]]["received"],
                    "late participant did not inherit or contribute")
            same(inherited, dict(generation=2, model=parent["model_id"], education=parent["education"],
                                 bytes=inherited["bytes"]), "late model or education")
        measurement = observations(audit, rows, book, handover, tip, plans, losses)
        before = by_round[parent["generation"]-1] if parent["generation"] else {}
        for field in ("control_reads", "control_writes", "published_control_bytes", "received"):
            measurement[field] = sum(r[field] - before.get(a, {}).get(field, 0) for a, r in rows.items())
        summaries.append(measurement)
        parent = tip
    span = max(r["installed"] for r in by_round[-1].values()) - min(r["started"] for r in by_round[0].values())
    require(0 < span <= wall, "bad run span")
    count = sum(r["incorporated"] for r in summaries)
    inputs = sum(r["approved_inputs"] for r in summaries)
    require(inputs == parent["education"]["tokens"], "input total differs from signed history")
    totals = {k: sum(c[k] for c in costs.values()) for k in costs[audits[0]]
              if all(k in c for c in costs.values())}
    return dict(scope="single_host_report_replay", partial=partial, environment=report["environment"],
        setup_head=report["setup_head"], commit=report["commit"], pin=actual_pin, externally_pinned=pin is not None,
        conductors=report["conductors"], measured_actors=len(actors), initial_trainers=population,
        seconds=wall, training_through_installation_seconds=span, incorporated=count, approved_inputs=inputs,
        contributions_per_hour_including_setup=count*3600/wall, inputs_per_hour_including_setup=inputs*3600/wall,
        inputs_per_hour_during_rounds=inputs*3600/span, inherited_bytes=newcomer["inherited"]["bytes"] if late else 0,
        rounds=summaries, counters=costs, counter_totals=totals,
        reported_persistent_stops=sum(a.get("stopped") is True for a in actors.values() if a["role"] == "train"),
        limitations=["Signatures bind tensor commitments and reported scores. No raw tensor replay.",
                     "Actor observations and elapsed times are unsigned. No independent device proof.",
                     "Received artifact counters include checkpoints and exclude transport overhead."])


def unique(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def load(path):
    with path.open("rb") as stream:
        raw = stream.read(16 * 1024**2 + 1)
    require(len(raw) <= 16 * 1024**2, "oversized report")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=lambda _: require(False, "invalid number"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path, nargs="?", default=DEFAULT)
    cli.add_argument("--pin", help="independently trusted original schema 3 policy digest")
    cli.add_argument("--partial", action="store_true", help="allow absent shutdown counters after a complete prefix")
    args = cli.parse_args()
    try:
        summary = verify(load(args.report), pin=args.pin, partial=args.partial)
    except (OSError, InvalidSignature, KeyError, IndexError, ValueError, TypeError, AttributeError,
            OverflowError, RecursionError) as err:
        cli.exit(1, f"Report rejected ({type(err).__name__}). {err}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
