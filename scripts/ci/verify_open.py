"""Replay a sanitized, single-host open-prefix rehearsal without contacting a conductor.

The independent schema 3 pin authenticates the founding policy. Committees
sign commitments and aggregate evidence. Participant observations are unsigned.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from velveteen import authority, education, open_receipt
from velveteen.generations import _id
from velveteen.open_registry import OPEN_RULES, OpenRegistry
from velveteen.synchronization import RoundPolicy, SyncPolicy

if __package__:
    from .verify_parallel import HOLDOUTS, load, number, overlap, require, same
else:
    from verify_parallel import HOLDOUTS, load, number, overlap, require, same


DEFAULT = Path(__file__).resolve().parents[2] / "evidence/open-prefix-v1/native.json"


def _registry(delegation, pin):
    network = SyncPolicy.parse(delegation["network"])
    policy = network.education
    require(network.export()["schema"] == 4 and network.rounds == RoundPolicy()
            and network.evaluation_datasets == HOLDOUTS and policy["generation"] == 0
            and policy["legacy"] == education.policy_for(network.members)
            and policy.get("prefix_index_v1") == 4 and len(policy["issuers"]) == 4,
            "unexpected native enrollment policy or holdouts")
    require(pin is None or policy["previous"] == pin, "different original policy pin")
    charter = authority.proposal(network, network.seed, policy["issuers"], rules=OPEN_RULES)
    # Constructing the registry and replaying its records does not read or write this path.
    registry = OpenRegistry(Path("offline.json"), network, charter, delegation["endorsements"])
    same(delegation, registry.export(), "open charter, issuer set or endorsements")
    return registry


def _observations(rows, record, reserved, previous_end, seen):
    """Check unsigned observations against the signed aggregate and each other."""
    manifest = record["manifest"]
    layout = record["root_certificate"]["layout"]
    summary = manifest["root"]["summary"]
    require(isinstance(rows, list) and len(rows) == summary["count"] == layout["assigned"],
            "incomplete observations or assignments in the full-participation rehearsal")
    agents, intervals, counts = set(), [], Counter()
    for row in rows:
        agent, prefix = row["agent"], row["prefix"]
        require(_id(agent) and agent not in reserved and agent not in agents
                and isinstance(prefix, str) and prefix and agent[7:].startswith(prefix),
                "duplicate, reserved or misplaced observed identity")
        agents.add(agent)
        for key in ("work", "contribution"):
            value = row[key]
            require(_id(value) and value not in seen, "missing or repeated observed work or contribution")
            seen.add(value)
        require(row["model"] == manifest["model_id"] and row["weight_hash"] == manifest["weight_hash"],
                "observed installation differs from the certified checkpoint")
        require(number(row["step"], integer=True) == 12, "unexpected optimizer step count")
        first = number(row["first_step_ns"], integer=True)
        last = number(row["last_step_ns"], integer=True)
        require(previous_end <= first < last, "invalid or overlapping generation times")
        intervals.append((first, last, prefix))
        counts[prefix] += 1
    prefixes = sorted(counts)
    require(2 <= len(prefixes) == summary["groups"] and max(counts.values()) <= 3
            and prefixes[0] == summary["first_shard"] and prefixes[-1] == summary["last_shard"]
            and not any(b.startswith(a) for a, b in zip(prefixes, prefixes[1:]))
            and {p[0] for p in prefixes} == layout["children"].keys(),
            "observed pages do not cover the certified prefix range")
    require(2 * sum(r["step"] for r in rows) == summary["windows"],
            "reported work differs from approved input windows")
    return overlap(intervals), max(last for _, last, _ in intervals)


def _growth(report):
    """Cross-check optional local measurements. They carry no approval authority."""
    rounds = report["rounds"]
    members = [{row["agent"] for row in r["observations"]} for r in rounds]
    new = members[-1] - members[0]
    inherited = report.get("inherited", [])
    require(isinstance(inherited, list) and len(inherited) == len(new)
            and all(group == members[0] | new for group in members[1:]),
            "inconsistent cohort or missing inheritance observations")
    first = rounds[0]["record"]["manifest"]
    total = 0
    for row in inherited:
        require(row["agent"] in new and number(row["generation"], integer=True) == 1
                and row["model"] == first["model_id"] and row["weight_hash"] == first["weight_hash"],
                "late learner did not inherit the approved first generation")
        new.remove(row["agent"])
        total += number(row["received"], integer=True, positive=True)
    if "stopped" not in report:
        require(not inherited, "missing Stop observations")
        return {}
    require(number(report["stopped"], integer=True) == len(members[-1])
            and number(report["conductors"], integer=True) == len(members[-1]) + 6
            and report["platform"] in ("linux", "darwin"), "invalid host or Stop observations")
    return dict(reported_stops=len(members[-1]), reported_conductors=report["conductors"],
                platform=report["platform"], elapsed_seconds=number(report["seconds"], positive=True),
                reported_late_joiners=len(inherited), reported_inherited_bytes=total)


def verify(report, *, pin=None):
    """Verify all certificates before examining any measurement as evidence."""
    rounds = report["rounds"]
    require(isinstance(rounds, list) and rounds, "no complete rounds")
    registry = _registry(report["delegation"], pin)
    _, tip = registry.replay([row["record"] for row in rounds])
    reserved = set(registry.network.members) | set(registry.charter["eligible"])
    results, seen, end = [], set(), 0
    for row in rounds:
        record = row["record"]
        manifest = record["manifest"]
        progress, summary = manifest["education"], manifest["root"]["summary"]
        timing, end = _observations(row["observations"], record, reserved, end, seen)
        results.append(dict(generation=manifest["generation"], model_id=manifest["model_id"],
                            weight_hash=manifest["weight_hash"], parent_model_id=manifest["parent_model_id"],
                            incorporated=summary["count"], pages=summary["groups"], windows=summary["windows"],
                            approved_inputs=summary["windows"] * manifest["architecture"]["context_length"],
                            cumulative_inputs=progress["tokens"], studied_stage=progress["studied"],
                            next_stage=progress["stage"], retention_before=progress["before"],
                            retention_after=progress["after"], holdouts=manifest["losses"],
                            observed_overlap=timing))
    return dict(**_growth(report), scope="single_host_open_prefix_replay", original_pin=registry.education["previous"],
                externally_pinned=pin is not None, final_model_id=tip["model_id"],
                final_weight_hash=tip["weight_hash"], approved_inputs=tip["education"]["tokens"],
                incorporated=sum(row["incorporated"] for row in results), rounds=results,
                limitations=[
                    "Without an independently supplied pin, trust starts with the report's own policy.",
                    "Committee signatures attest to aggregate evidence. No individual update, checkpoint bytes, "
                    "or numerical evaluations are independently reproduced here.",
                    "Unsigned observations can be checked for consistency only. Overlap compares first and last "
                    "completed step timestamps from one host. It cannot establish physical device count, "
                    "simultaneous CPU execution, or a speedup.",
                    "A valid prefix alone cannot establish that no later generation exists.",
                ])


def check_receipt(report, saved, agent):
    """Match one local proof to a previously authenticated report and local identity."""
    for row in report["rounds"]:
        manifest = row["record"]["manifest"]
        if manifest["model_id"] == saved["model"]:
            for claim in row["observations"]:
                if claim["agent"] == agent:
                    status = open_receipt.verify(manifest, saved["proof"], agent,
                                                 claim["work"], claim["contribution"])
                    return dict(generation=manifest["generation"], agent=agent, status=status)
    raise ValueError("no observation for the selected learner and model")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--pin", help="independently trusted original schema 3 policy digest")
    parser.add_argument("--receipt", type=Path, help="local inclusion.json for a single learner and checkpoint")
    parser.add_argument("--agent", help="expected local signing identity for --receipt")
    args = parser.parse_args(argv)
    if args.receipt is not None or args.agent is not None:
        if args.receipt is None or not _id(args.agent) or not _id(args.pin):
            parser.error("checking a local receipt requires --receipt, --agent and an independent --pin")
    try:
        report = load(args.report)
        summary = verify(report, pin=args.pin)
        if args.receipt is not None:
            summary["local_receipt"] = check_receipt(report, load(args.receipt), args.agent)
    except (OSError, KeyError, IndexError, ValueError, TypeError, AttributeError,
            OverflowError, RecursionError) as err:
        parser.exit(1, f"Report rejected ({type(err).__name__}). {err}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
