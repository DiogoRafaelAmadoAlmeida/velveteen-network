"""One offline CPU experiment with disposable identities and simulated committees.

Only local optimizer jobs run in parallel. There are no participant processes,
network calls, Holochain cells or peer transfers in this arithmetic test. Keep
the temporary files private. Only aggregate observations go to standard output.
The audit retains one signed update per contributor for the flat comparison.
Normal lesson expiry, eligibility checks and activation thresholds apply.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from itertools import groupby
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import torch

from run_parallel import fixtures
from verify_parallel import overlap, require
from velveteen import authority, education, enrollment as en, open_registry
from velveteen.catalog import SPLITS
from velveteen.checkpoint import load_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import load_prepared_dataset
from velveteen.federation import load_and_verify_contribution
from velveteen.generations import ActiveModelRegistry
from velveteen.identity import create_identity
from velveteen.learning import Learning
from velveteen.learning_control import exclusive
from velveteen.model import VelveteenLM
from velveteen.open_schedule import books, fold
from velveteen.open_training import _book
from velveteen.parallel_reduction import Reduction, slot, validate_losses
from velveteen.prefix_reduction import PrefixReduction, plan_slot, result_slot
from velveteen.scheduling import LANES
from velveteen.synchronization import RoundPolicy, SyncPolicy

STEPS = 12
DEFAULT_CONTRIBUTORS = 24
DEFAULT_PROCESSES = 2


def single_thread():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def identities(root, name, count):
    paths = (root / f"{name}-{i}" / "identity" for i in range(count))
    return {create_identity(path)["agent_id"]: path for path in paths}


def provision(root, seed, evaluation, contributors):
    founders = identities(root, "founder", 2)
    issuers = identities(root, "issuer", 4)
    reviewers = identities(root, "reviewer", 4)
    holdouts = [load_prepared_dataset(p).manifest["dataset_id"] for p in evaluation]
    state = ActiveModelRegistry(root / "genesis.json").initialize(
        seed, set(founders), holdouts, round_policy=RoundPolicy(), education_policy=education.policy_for(set(founders)))
    original = SyncPolicy.from_registry(state)
    parent = state["active"]
    # Size this disposable fixture's rolling grant budget within the protocol limit.
    transition = en.proposal(original, parent, issuers, rate_seconds=60, replicas=4,
                             quota=min(65536, max(256, contributors)))
    network = en.upgrade(original, transition, [
        en.endorse(original, parent, transition, key) for key in founders.values()])
    charter = authority.proposal(network, parent, reviewers, rules=open_registry.OPEN_RULES)
    approvals = [authority.endorse(network, parent, charter, key) for key in founders.values()]
    return (network, charter, approvals), issuers, reviewers


def pages(policy, keys, issuers):
    # Exercise mixed depths, including a sparse subtree below the first digit.
    first = min(keys)[7]
    for prefix, members in groupby(sorted(keys), key=lambda a: a[7:9] if a[7] == first else a[7]):
        offers = {}
        for agent in members:
            request = en.request(policy, keys[agent], 0)
            proofs = [en.authorize(policy, issuers[a], 0, request)
                      for a in en.registrars(policy, agent)[:en.threshold(policy)]]
            offers[agent] = dict(lease="".join(sorted(proofs)), steps=STEPS)
        yield prefix, offers


def reservations(plans, keys):
    """Audit the zero-based window ranges, including later passes through the same lane."""
    cursors = dict.fromkeys(map(str, range(LANES)), 0)
    remaining, seen = set(keys), set()
    for book, grants in plans:
        require(book["spec"]["prior"] == cursors and grants.keys() == book["assignments"].keys(),
                "page differs from the preceding reservations or grants")
        for owner, task in book["assignments"].items():
            lane = str(task["lane"])
            require(owner in remaining and task["owner"] == owner and task["id"] not in seen,
                    "repeated or unauthorized assignment")
            require(lane in cursors and task["offset"] == cursors[lane] and task["steps"] == STEPS
                    and task["batch"] == 2 and task["windows"] == 2 * STEPS, "incorrect lane reservation")
            cursors[lane] += task["windows"]
            remaining.remove(owner)
            seen.add(task["id"])
    require(not remaining and max(cursors.values()) - min(cursors.values()) <= 2 * STEPS,
            "incomplete or unbalanced lane coverage")
    return {lane: [0, end, end] for lane, end in cursors.items() if end}


def train(job):
    """Run one test identity's normal opt-in learner and retain its local output for inspection."""
    policy, seed, evaluation, sources, agent, key, book, lease = job
    root = key.parent
    cache = root / "material"
    cache.mkdir()
    for name, source in sources.items():
        (cache / name).symlink_to(source, target_is_directory=True)
    registry = open_registry.OpenRegistry(root / "active.json", *policy)
    registry.install(seed, [])
    learner = Learning(registry.path, key, None, evaluation, root / "rounds", STEPS, 1, 0, 15,
                       sync_policy=registry.network, education_cache=cache, download_limit=0)
    learner.registry = registry
    control = learner.control
    result = {}

    def record(path, signed):
        require(agent == signed["agent_id"], "wrong local signing key")
        result.update(folder=path, contribution=signed["contribution_id"], dataset=signed["dataset_id"])

    # Training prints per-step telemetry. Keep this CLI output to one aggregate report.
    with exclusive(control.owner), redirect_stdout(None):
        control.bind(agent, registry)
        require(not control.current()["enabled"], "new learner already enabled")
        control.set(True, agent)
        try:
            started = time.process_time()
            require(learner.parallel_lesson(book, lease, record), "local update withheld")
            result["lesson_cpu_seconds"] = time.process_time() - started
        finally:
            control.set(False, agent, control.current()["id"])
        require(control.is_set(), "local learner failed to stop")
    stats = learner.stats
    require(stats["step"] == STEPS and stats["work_id"] == book["assignments"][agent]["id"],
            "incomplete or incorrect assignment")
    group = (book["spec"]["shard"], stats["group"])
    report = json.loads((result["folder"].parent / "lesson.json").read_text())
    task = book["assignments"][agent]
    require(report["complete"] and report["dataset"] == result["dataset"] and report["lane"] == task["lane"]
            and report["offset"] == task["offset"] and report["processed"] == stats["processed"]
            and 0 < report["targets"] <= report["processed"], "wrong lesson report")
    return agent, dict(**result, targets=report["targets"], interval=(stats["first_step_ns"], stats["last_step_ns"], group),
                       rss=stats["rss"], positions=stats["processed"], reader=stats["assigned_source"])


def flat_reference(parent, active, network, results):
    """Check all FP32 weights against a separate, ordered FP64 sum of the signed leaves.

    The legacy batch API keeps its 16-client cap. This post-activation audit
    streams one verified bundle at a time and cannot propose a checkpoint.
    """
    config = ModelConfig.from_dict(parent["architecture"])

    def load(item):
        model = VelveteenLM(config).cpu()
        load_checkpoint(Path(item["run"]), model, expected_tokenizer_id=parent["tokenizer_id"])
        return model.state_dict()

    base, actual = load(parent), load(active)
    require(base.keys() == actual.keys() and len(base) == 15, "unexpected benchmark model tensor set")
    totals = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in base.items()}
    for agent, record in sorted(results.items()):
        verified = load_and_verify_contribution(
            record["folder"], expected_parent_id=parent["model_id"],
            expected_model_config_hash=en.digest(parent["architecture"])[7:],
            expected_architecture_version=config.architecture_version, expected_tokenizer_id=parent["tokenizer_id"],
            expected_context_length=config.context_length, base_state=base, max_update_norm=network.rounds.max_update_norm)
        require(verified.manifest["agent_id"] == agent
                and verified.manifest["contribution_id"] == record["contribution"]
                and verified.manifest["training_tokens"] == record["positions"], "reference identity or count mismatch")
        for name, value in verified.updates.items():
            totals[name].add_(value.double())
    for name, value in base.items():
        expected = (value.double() + totals[name] / len(results)).to(value.dtype)
        require(torch.equal(expected.contiguous().view(torch.uint8), actual[name].contiguous().view(torch.uint8)),
                f"flat reference differs for {name}")
    return len(base)


def process_limit(contributors, processes):
    if type(contributors) is not int or contributors < 2:
        raise ValueError("--contributors must be at least 2 for activation")
    if type(processes) is not int or processes < 1:
        raise ValueError("--processes must be positive")
    return min(processes, contributors)


def run(root, alice, readers, *, contributors=DEFAULT_CONTRIBUTORS, processes=DEFAULT_PROCESSES):
    workers = process_limit(contributors, processes)
    single_thread()
    start = time.monotonic()
    seed, evaluation = fixtures(root, alice, readers)
    sources = {"alice" if k == "pg-alice-11" else k: alice if k == "pg-alice-11" else readers / k for k in SPLITS}
    policy, issuers, reviewers = provision(root, seed, evaluation, contributors)
    registry = open_registry.OpenRegistry(root / "registry.json", *policy)
    auth, parent = registry.install(seed, [])
    keys = identities(root, "trainer", contributors)
    # This local audit retains its fixtures for a second, flat pass.
    # No production scheduler or committee has to materialize the full roster.
    plans = list(books(parent, registry.education, pages(registry.education, keys, issuers),
                       start=int(time.time()), page_size=3))
    lanes = reservations(plans, keys)

    # Each scheduled signer recomputes its assigned result with a separate
    # model instance before voting. All reviewer roles are simulated locally.
    trees = {a: PrefixReduction(Reduction(registry.authority(), parent, evaluation)) for a in reviewers}
    counts = Counter()

    def certify(purpose, calculate):
        proofs = []
        wanted = auth.charter["quorum" if purpose[0] == "final" else "work_quorum"]
        for agent in auth.panel(parent, *purpose)[:wanted]:
            tree = trees[agent]
            candidate = calculate(tree, agent)
            row = candidate[1] if isinstance(candidate, tuple) else candidate
            digest = en.digest(row)
            if not proofs:
                output, expected = candidate, digest
            require(expected == digest, "reviewer calculations diverged")
            proofs.append(tree.auth.vote(parent, *purpose, digest, reviewers[agent]))
        counts[purpose[0]] += 1
        return output, auth.certify(parent, *purpose, expected, proofs)

    allocations = {}

    def plan_leaves():
        for book, _ in plans:
            prefix = book["spec"]["shard"]
            allocations[prefix] = certify(plan_slot(prefix), lambda tree, _: tree.layout(book))
            yield prefix, allocations[prefix]

    def branch(prefix, children):
        allocations[prefix] = certify(plan_slot(prefix),
            lambda tree, _: tree.branch(prefix, [c[0] for c in children.values()]))
        return allocations[prefix]

    layout, layout_proof = fold(plan_leaves(), branch)
    require(layout["assigned"] == contributors, "incomplete schedule")
    jobs = []
    for book, grants in plans:
        plan, allocation = allocations[book["spec"]["shard"]]
        auth.verify(parent, *plan_slot(plan["prefix"]), en.digest(plan), allocation)
        checked, accepted = _book(next(iter(trees.values())), dict(spec=book["spec"], grants=grants), plan)
        jobs.extend((policy, seed, evaluation, sources, a, keys[a], checked, lease) for a, lease in accepted.items())
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=single_thread) as pool:
        results = dict(pool.map(train, jobs))
    require(results.keys() == keys.keys() and all(len({r[k] for r in results.values()}) == contributors
            for k in ("dataset", "contribution")), "missing or duplicated training results")

    def page_results():
        for book, grants in plans:
            prefix = book["spec"]["shard"]
            plan, _ = allocations[prefix]
            (local, work, _), certificate = certify(slot(0, 0, prefix),
                lambda tree, _: tree.red.work(book, 0, grants, lambda a: results[a]["folder"]))
            (sums, row), proof = certify(result_slot(plan),
                lambda tree, _: tree.page(book, grants, work, certificate, local))
            yield prefix, (plan, row, proof, sums)

    def combine(prefix, children):
        plan, allocation = allocations[prefix]
        (sums, row), proof = certify(result_slot(plan), lambda tree, _: tree.combine(plan, allocation, children.get))
        return plan, row, proof, sums

    final_plan, row, proof, sums = fold(page_results(), combine)
    summary = row["summary"]
    require(final_plan == layout and summary["count"] == contributors and summary["lanes"] == lanes
            and summary["windows"] == contributors * STEPS * 2, "changed plan or incomplete root")
    evidence = dict(layout=layout, layout_proof=layout_proof, proof=proof)

    def finalize(tree, agent):
        target = reviewers[agent].parent / "candidate"
        manifest = open_registry.candidate(tree.red, sums, row, evidence, target)
        open_registry.verify_manifest(tree.auth, parent, manifest, evidence)
        return manifest

    manifest, certificate = certify(("final", 0), finalize)
    record = dict(manifest=manifest, certificate=certificate, root_certificate=evidence)
    target = reviewers[auth.panel(parent, "final", 0)[0]].parent / "candidate"
    _, active = registry.install(target, [record])
    require(active == open_registry.OpenRegistry(registry.path, *policy).checked_training_state()["active"],
            "activated history cannot replay")
    tensors = flat_reference(parent, active, registry.network, results)
    positions = sum(r["positions"] for r in results.values())
    approved = active["education"]
    require(approved["count"] == contributors and approved["windows"] == summary["windows"]
            and positions == approved["windows"] * parent["architecture"]["context_length"]
            == approved["tokens"], "approved position count differs")
    validate_losses(registry.network, manifest["losses"])
    intervals = overlap([r["interval"] for r in results.values()])
    require(intervals["peak_workers"] <= workers, "measured overlap exceeds the process limit")
    return dict(scope="offline CPU test with simulated committees, no network or peer transfers",
                rules=open_registry.OPEN_RULES, contributors=contributors, optimizer_steps=contributors*STEPS,
                assigned_lanes=len(lanes), positions=positions, loss_targets=sum(r["targets"] for r in results.values()),
                pages=len(plans), groups=row["summary"]["groups"],
                max_page=max(len(grants) for _, grants in plans), certificates=dict(counts),
                readers=dict(Counter(r["reader"] for r in results.values())),
                final_signatures=len(certificate["signatures"]), generation=active["generation"],
                losses=manifest["losses"], weight_hash=active["weight_hash"], flat_byte_equal_tensors=tensors,
                training_process_limit=workers, torch_threads_per_process=1,
                total_lesson_cpu_seconds=round(sum(r["lesson_cpu_seconds"] for r in results.values()), 3),
                step_intervals=intervals,
                max_reported_worker_rss_mib=max((r["rss"] for r in results.values() if r["rss"] is not None),
                                                default=None),
                elapsed_seconds=round(time.monotonic()-start, 3))


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alice", type=Path, required=True, help="prepared, pinned Alice split")
    parser.add_argument("--readers", type=Path, required=True, help="directory with prepared Aesop and Reader splits")
    parser.add_argument("--contributors", type=int, default=DEFAULT_CONTRIBUTORS,
                        help="disposable contributor identities, minimum 2 (default %(default)s)")
    parser.add_argument("--processes", type=int, default=DEFAULT_PROCESSES,
                        help="maximum concurrent one-thread training jobs (default %(default)s)")
    args = parser.parse_args(argv)
    try:
        process_limit(args.contributors, args.processes)
    except ValueError as error:
        parser.error(str(error))
    return args


if __name__ == "__main__":
    args = options()
    with TemporaryDirectory(prefix="velveteen-offline-") as directory:
        report = run(Path(directory), args.alice.resolve(), args.readers.resolve(),
                     contributors=args.contributors, processes=args.processes)
        print(json.dumps(report, indent=2, sort_keys=True))
