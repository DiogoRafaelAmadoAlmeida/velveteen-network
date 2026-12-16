"""One disposable participant process. Only this process controls its loopback dashboard."""
from __future__ import annotations

import json
import os
import signal
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from contextlib import ExitStack

import torch

from run_education import request, stop_training
from run_parallel import bridge
from velveteen import enrollment as en, scheduling
from velveteen.catalog import SPLITS
from velveteen.checkpoint_sync import _durable_json
from velveteen.federation import aggregate_contributions
from velveteen.generations import model_identity
from velveteen.learning import Learning
from velveteen.learning_control import exclusive
from velveteen.parallel_network import Channel, discover, wait_for
from velveteen.parallel_window import apply_for_work, select, allocation, replace_expired
from velveteen.parallel_reduction import depth, slot, FANOUT
from velveteen.server import ContributionService, LocalHTTPServer


def start_dashboard(channel, evaluation, alice, readers, stack, *, rehearsal=None, manual_port=None):
    path = channel.root
    material = path/"material"
    material.mkdir(exist_ok=True)
    for k in SPLITS:
        target = material/("alice" if k == "pg-alice-11" else k)
        if not target.exists():
            target.symlink_to(alice if k == "pg-alice-11" else readers/k, target_is_directory=True)
    learner = Learning(channel.registry.path, channel.key, None, evaluation, path/"rounds", 12, 1, 0, 15,
                       sync_policy=channel.network, education_cache=material, download_limit=0)
    learner.registry = channel.registry
    control = learner.control
    stack.enter_context(exclusive(control.owner))
    control.bind(channel.agent, channel.registry)
    client = channel.client
    service = ContributionService(base_run=path/"empty", dataset_dir=None, identity_path=channel.key,
                admin_url=client.admin_url, app_url=client.app_url, token_file=client.token_path, role_name="velveteen",
                output_dir=path/"unused", shared_dir=path/"shared", agent_name="parallel test",
                steps=1,num_threads=1,model_registry=channel.registry)
    web = LocalHTTPServer(rehearsal.dashboard_port if rehearsal else manual_port or 0, None,
                          path/"network.json", service, channel.registry)
    stack.callback(web.server_close)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    stack.callback(web.shutdown)
    node = SimpleNamespace(control=control, web=web)
    if manual_port is not None:
        print(f"Local training dashboard http://127.0.0.1:{web.server_port}", flush=True)
        return learner, node
    assert not control.job()["enabled"]
    if rehearsal:
        stack.callback(stop_training, node)
        rehearsal.authorize(node, request)
    else:
        assert request(node, {"confirm_share": True})["enabled"]
    return learner, node


def actor(path, port, role, pin, seed, evaluation, alice, readers, workers, rounds, late, *, rehearsal=None):
    def shutdown(signum, frame):
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM, shutdown)
    torch.set_num_threads(1)
    born = time.monotonic()
    def event(*args):
        print(path.name, round(time.monotonic()-born, 2), *args, flush=True)

    with ExitStack() as stack:
        client = rehearsal.client if rehearsal else bridge(path, port)
        stack.callback(client.close)
        registry = rehearsal.registry if rehearsal else wait_for(
            "dual-authorized committee", lambda: discover(client, pin, path/"active.json"), 480)
        event("verified committee charter")
        channel = Channel(client, path/"agent", registry, timeout=rehearsal.timeout if rehearsal else 900)
        network = registry.network
        # The lowest original ID is a nonvoting reference observer. Its
        # reference calculation uses Holochain pulls after approval, never peer files.
        channel.reference_auditor = min(network.members)
        channel.resolve([*channel.auth.charter["eligible"], channel.reference_auditor])
        channel.transfer.start(client)
        stack.callback(channel.transfer.close)
        event("transfer provider ready")
        history, events, parent = [], [], network.seed
        measurement = dict(role=role, agent=channel.agent, rounds=events, pid=os.getpid())
        if late:
            for _ in range(late):
                record, providers = channel.finalized(parent)
                history.append(record)
                _, parent = registry.replay(history)
            event("verified metadata through", parent["generation"])
        else:
            channel.auth, parent = registry.install(seed, [])
        if role == "train":
            learner, node = start_dashboard(channel, evaluation, alice, readers, stack, rehearsal=rehearsal)
            event("dashboard enabled")
        if role == "audit":
            _durable_json(path/"public.json", registry.export())
        for height in range(late+1, rounds+1):
            start = time.monotonic()
            channel.completed = None
            expected = workers + int(height >= 3)
            replacement = height == 2
            row = {"generation": height, "started": start, "reviewed": []}
            if role == "train":
                if learner.control.is_set():
                    raise InterruptedError("no consent")
                apply_for_work(channel, parent, 12, learner.control)
                event("offered capacity", height)
            if channel.agent == network.education["issuers"][0]:
                select(channel, parent, expected, reserve=int(replacement), lead=45,
                       lease_seconds=120 if replacement else 480, collection=360)
            book, grants, cert = allocation(channel, parent)
            event("certified window", height, len(grants), "authorized")
            if role == "train" and channel.agent not in grants:
                raise RuntimeError("offer missed the certified window, no training or checkpoint transfer")
            if role == "review":
                channel.transfer.authorized.update(channel.resolve(grants))
            if role == "audit":
                row.update(spec=book["spec"], grants=grants, allocation=cert)
            if late and height == late+1:
                assert not registry.path.exists()
                parent = wait_for("late checkpoint", lambda: inherit_late(channel, history, providers), 240)
                measurement["inherited"] = {"generation": parent["generation"], "model": parent["model_id"],
                                            "education": parent["education"], "bytes": channel.transfer.transferred_bytes}
                event("inherited", parent["generation"])
            row["allocation_seconds"] = time.monotonic()-start
            def train():
                task = book["assignments"][channel.agent]
                time.sleep(max(0, task["start"] + task["group"]*.04 - time.time()))
                def post(folder, signed):
                    channel.submission(parent, book, grants[channel.agent], folder, signed, learner.control)
                    row["contribution"] = signed["contribution_id"]
                ok = learner.parallel_lesson(book, grants[channel.agent], post)
                if not ok:
                    raise RuntimeError(f"lesson withheld: {learner.control.job()['phase']}")
                row.update({k: learner.stats[k] for k in ("first_step_ns","last_step_ns","rss","cpu","step",
                                                           "work_id","group","stream","attempt","assigned_source")})
                event("published", height, "group", task["group"], "attempt", task["attempt"])

            interrupted = False
            if role == "train" and channel.agent in book["assignments"]:
                if replacement and channel.agent == book["groups"][0][0]:
                    # Inject one disappearance between actual optimizer steps.
                    original = learner._status
                    def interrupt(phase, **fields):
                        original(phase, **fields)
                        if phase == "training" and learner.stats.get("step") == 1:
                            learner.control.set(False, channel.agent, learner.control.current()["id"])
                    learner._status = interrupt
                    try:
                        train()
                        raise AssertionError("interrupted lesson must not publish")
                    except InterruptedError:
                        assert learner.control.is_set() and "contribution" not in row
                        row.update(interrupted=True, abandoned=book["assignments"][channel.agent]["id"])
                        interrupted = True
                        event("interrupted mid-lesson")
                    finally:
                        learner._status = original
                else:
                    train()
            if replacement:
                book, handover = replace_expired(channel, parent, book, grants)
                if role == "audit":
                    row.update(events=book["events"], replacement=handover, receipts=channel.completed)
                if (role == "train" and channel.agent in book["assignments"]
                        and book["assignments"][channel.agent]["attempt"]):
                    train()
                    row["reassignment_seconds"] = time.time()-book["assignments"][channel.agent]["start"]
            candidate = None
            if role == "review":
                candidate = channel.review(parent, book, grants, evaluation, row["reviewed"])
                event("reviewed", height, len(row["reviewed"]), "nodes")
            record, providers = channel.finalized(parent)
            history.append(record)
            row["finalized"] = time.monotonic()
            event("approved", height, record["manifest"]["education"]["count"])
            if role == "audit":
                row["record"] = record
                row["work"], row["reductions"] = [], []
                group_count = len(book["groups"])
                for level in range(depth(group_count)+1):
                    for i in range((group_count+FANOUT**level-1)//FANOUT**level):
                        result, proof, votes = channel.await_certificate(parent, *slot(level, i))
                        evidence = next(v["evidence"] for v in votes.values()
                                        if en.digest(v["evidence"]) == result["inputs"])
                        row["work" if not level else "reductions"].append(
                            dict(result=result, certificate=proof, evidence=evidence))
                # Separate post-finality reference. It cannot publish a vote or change a decision.
                admitted = {r["agent"]: r["id"] for g in row["work"] for r in g["evidence"] if "id" in r}
                channel.resolve(admitted)
                row["offers"] = {}
                bundles = [channel.receive_leaf(parent, book, grants[a], a, certified_id=cid, audit=row["offers"])
                           for a, cid in admitted.items()]
                check = path/f"reference-{height}"
                aggregate_contributions(base_run=Path(parent["run"]), contribution_dirs=bundles,
                    trusted_agent_ids=set(admitted), evaluation_dataset_dir=evaluation[0], output_dir=check,
                    max_regression=0, network_parent_id=parent["model_id"])
                identity = model_identity(check, parent["model_id"])
                assert record["manifest"]["weight_hash"] == identity["weight_hash"]
                row["reference"] = identity["weight_hash"]
                candidate = check
                event("flat reference matches", height)
            parent = (channel.inherit(history, providers, candidate) if candidate is not None
                      else wait_for("verified checkpoint", lambda: inherit_late(channel, history, providers),
                                    300, interval=4))
            row.update(model=parent["model_id"], weight_hash=parent["weight_hash"],
                       installed=time.monotonic(), received=channel.transfer.received,
                       install_seconds=channel.transfer.sync_seconds,
                       control_reads=channel.reads, control_writes=channel.writes,
                       published_control_bytes=channel.control_bytes)
            events.append(row)
            if role == "train":
                learner.stats.update(aggregation_level=depth(len(book["groups"])), committee="Finalized",
                                     reassigned=sum(t["attempt"] for t in book["assignments"].values()),
                                     incorporated_total=parent["education"]["count"], generation=height,
                                     authorized=len(grants), received=channel.transfer.received)
                learner._status("activated")
                if interrupted and height < rounds:
                    assert request(node, {"confirm_share": True})["enabled"]
            _durable_json(path/"measurement.json", measurement)
            if height == rounds:
                channel.send({"model": parent["model_id"]}, "installed", parent["model_id"])
                if role == "train":
                    wait_for("reference completion", lambda: channel.reference_auditor in channel.messages(
                              "installed", parent["model_id"]), 480, interval=3)
                if role == "review":
                    required = set(grants) | {channel.reference_auditor}
                    wait_for("final installations", lambda: required <= channel.messages(
                              "installed", parent["model_id"]).keys(), 480, interval=3)
            elif role == "train":
                time.sleep(learner.cooldown)
        if role == "train":
            stop_training(node)
            measurement["stopped"] = not type(learner.control)(registry.path).current()["enabled"]
        measurement.update(seconds=time.monotonic()-born, control_reads=channel.reads, control_writes=channel.writes,
                           control_bytes=channel.control_bytes, cache_bytes=channel.transfer._usage())
        _durable_json(path/"measurement.json", measurement)
        event("finished")


def inherit_late(channel, history, providers):
    try:
        return channel.inherit(history, providers)
    except RuntimeError as err:
        if "no verified checkpoint provider" not in str(err):
            raise
        return None
