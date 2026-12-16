"""Private Holochain lab observers. Population and Stop thresholds are test assertions only."""
import os
import signal
import threading
import time
from contextlib import ExitStack
from itertools import count

import torch

from parallel_actor import start_dashboard
from run_education import stop_training
from run_parallel import bridge
from verify_parallel import overlap
from velveteen.checkpoint_sync import _durable_json
from velveteen.open_admission import Registrar
from velveteen.open_registry import OpenRegistry
from velveteen.open_training import Allocation, OpenChannel, Review, catch_up, inherit, learn, prune_approved, serve
from velveteen.parallel_network import discover, wait_for


def verify_trial(results, workers, rounds, open_joiners=0):
    trainers = [v for v in results.values() if v["role"] == "train"]
    reviewers = [v for v in results.values() if v["role"] == "review"]
    late = [v for v in trainers if v.get("join_generation") == 1]
    if (len(trainers) != workers + open_joiners or len(late) != open_joiners or len(reviewers) != 4
            or len(trainers) + len(reviewers) != len(results)
            or len({v["agent"] for v in results.values()}) != len(results)
            or any(v.get("stopped") is not True for v in trainers)
            or any(type(v.get("join_generation", 0)) is not int or v.get("join_generation", 0) not in (0, 1)
                   or v.get("join_generation") and v["role"] != "train"
                   or len(v["rounds"]) != rounds - v.get("join_generation", 0) for v in results.values())):
        raise ValueError("incomplete trial or missing durable Stop")
    observed = []
    for index in range(rounds):
        rows = [v["rounds"][index] for v in reviewers]
        training = [v["rounds"][index - v.get("join_generation", 0)] for v in trainers
                    if v.get("join_generation", 0) <= index]
        expected = workers + (open_joiners if index else 0)
        tip = rows[0]["record"]["manifest"]
        if not index:
            for actor in late:
                previous = actor.get("inherited", {})
                if (previous.get("generation") != 1 or previous.get("model") != tip["model_id"]
                        or previous.get("weight_hash") != tip["weight_hash"]
                        or type(previous.get("received")) is not int or previous["received"] <= 0):
                    raise ValueError("late participant did not inherit the certified V1 checkpoint")
        summary = tip["root"]["summary"]
        if (len(training) != expected or any(r["record"]["manifest"] != tip
                or r["model"] != tip["model_id"] or r["weight_hash"] != tip["weight_hash"] for r in rows + training)
                or len({r.get("contribution") for r in training}) != expected
                or any(not r.get("contribution") for r in training)
                or tip["generation"] != index + 1 or summary["count"] != expected
                or len({r["work"] for r in training}) != expected
                or len({r["prefix"] for r in training}) < 2):
            raise ValueError("missing convergence or multi-page approval")
        peak = overlap([(r["first_step_ns"], r["last_step_ns"], r["prefix"]) for r in training])["peak_workers"]
        if peak < 2:
            raise ValueError("no concurrent optimizer intervals observed")
        observed.append(dict(generation=index+1, members=expected, overlapping_intervals=peak,
                             pages=summary["groups"], windows=summary["windows"], model=tip["model_id"]))
    return observed


def join_first(ch, learner):
    """A fresh trainer must independently enroll and pull the certified V1 checkpoint."""
    if ch.registry.path.exists() or ch.transfer.received:
        raise ValueError("growth trial requires a fresh local registry and transfer cache")
    ch.control = learner.control
    ch.check_consent()
    learner._status("awaiting_synchronization")
    parent = catch_up(ch)
    if (parent["generation"] != 1 or ch.transfer.received <= 0
            or ch.registry.checked_training_state()["active"] != parent):
        raise ValueError("late participant did not install the verified first generation")
    return dict(generation=1, model=parent["model_id"], weight_hash=parent["weight_hash"],
                received=ch.transfer.received)


def actor(path, port, role, pin, seed, evaluation, alice, readers, workers, rounds, late, *, open_joiners=0):
    if late and (role != "train" or late != 1 or not open_joiners or rounds < 2 or seed is not None):
        raise ValueError("only a seedless trainer may join after V1")
    def shutdown(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, shutdown)
    torch.set_num_threads(1)
    born = time.monotonic()

    def event(*args):
        print(path.name, round(time.monotonic()-born, 2), *args, flush=True)

    with ExitStack() as stack:
        client = bridge(path, port, sharded=True)
        stack.callback(client.close)
        registry = wait_for("open charter", lambda: discover(
            client, pin, path/"active.json", registry_type=OpenRegistry), 900)
        ch = OpenChannel(client, path/"agent", registry, timeout=1200)
        if not late:
            ch.auth, parent = registry.install(seed, [])
        ch.transfer.start(client)
        stack.callback(ch.transfer.close)
        event("verified separate delegation and started native provider")
        details = dict(role=role, agent=ch.agent, pid=os.getpid(), rounds=[])

        def observed(row, active, record):
            row.update(record=record, model=active["model_id"], weight_hash=active["weight_hash"],
                       installed=time.monotonic(), received=ch.transfer.received,
                       control_reads=ch.reads, control_writes=ch.writes, control_bytes=ch.control_bytes)
            event("installed", active["generation"], record["manifest"]["root"]["summary"]["count"])
            if rounds:
                details["rounds"].append(row)
                _durable_json(path/"measurement.json", details)

        if role == "train":
            if not rounds:
                learner, _ = start_dashboard(ch, evaluation, alice, readers, stack, manual_port=0)
                return serve(ch, learner)
            learner, node = start_dashboard(ch, evaluation, alice, readers, stack)
            stack.callback(stop_training, node)
            event("disposable dashboard opted in")
            if late:
                details.update(join_generation=1, inherited=join_first(ch, learner))
                _durable_json(path/"measurement.json", details)
                event("enrolled and inherited certified V1", details["inherited"]["received"], "bytes")

            def installed(row, active, record):
                observed(row, active, record)
                if active["generation"] == rounds:
                    stop_training(node)

            learn(ch, learner, observed=installed)
            details["stopped"] = learner.control.is_set()
        else:
            _durable_json(path/"public.json", registry.export())
            registrar = Registrar(client, ch.network.education, ch.key, test_only_auto_grant=True)
            history = []
            for height in (range(1, rounds+1) if rounds else count(1)):
                stop, errors = threading.Event(), []

                def sweep(active):
                    try:
                        while not stop.is_set():
                            try:
                                row = registrar.step(active)
                            except (TimeoutError, RuntimeError) as err:
                                if not any(w in str(err).lower() for w in ("timeout", "timed out", "unresponsive")):
                                    raise
                                stop.wait(2)
                                continue
                            if row["granted"]:
                                event("issued", len(row["granted"]), "grant(s)")
                            # Leave room for late cells to register. All four
                            # reviewers also serve checkpoint requests and
                            # inspect the DHT on the same laboratory host.
                            stop.wait(.1 if row["granted"] else .5)
                    except Exception as exc:
                        errors.append(exc)
                        event("registrar interrupted", type(exc).__name__)

                thread = threading.Thread(target=sweep, args=(parent,), daemon=True)
                thread.start()
                try:
                    allocation = Allocation(ch, parent)
                    while True:
                        try:
                            if ch.agent == allocation.proposer:
                                event("collecting signed capacity", height)
                                if rounds:
                                    extra = open_joiners if height > 1 else 0
                                    allocation.propose(minimum=workers + extra, lead=min(300, 90 + 15 * extra),
                                                       page_size=1)
                                else:
                                    allocation.propose()
                                event("published prefix tree", height)
                            layout = allocation.certify()
                            break
                        except TimeoutError:
                            if rounds or errors:
                                raise
                    event("quorum approved", layout["assigned"], "assignments")
                finally:
                    stop.set()
                    thread.join()
                if errors:
                    raise errors[0]
                review = Review(allocation, evaluation)
                local = review.visit()
                event("checked", review.work, "groups and", review.branches, "branches")
                record, providers = ch.finalized(parent)
                history.append(record)
                parent = inherit(ch, history, providers, local)
                observed(dict(groups_checked=review.work, branches=review.branches, pages=review.pages), parent, record)
                policy = ch.network.education
                ch.transfer.finish_parent(keep_checkpoints=(height-policy["generation"]) % policy["epoch_length"] != 0)
                review.retire()
                prune_approved(ch)
            # Hold the last provider independently for stragglers. No global
            # installation mailbox, roster barrier or permission to train again.
            time.sleep(60)
        details.update(seconds=time.monotonic()-born, cache_bytes=ch.transfer._usage())
        _durable_json(path/"measurement.json", details)
        event("finished")
