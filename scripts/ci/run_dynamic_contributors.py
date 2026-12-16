"""Exercise opt-in contribution rounds across independent Holochain conductors.

Run once on each of two native hosts with the same private test network seed.
The only prearranged inputs are the seed model, holdout and network settings.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import torch

from inject_round_faults import submit_fault
from run_native_peer_exchange import (
    REPO_ROOT, issue_token, join_peer, sandbox_command, start_sandbox_process,
    stop_sandbox_conductor, wait_for_port,
)
from velveteen.dataset import load_prepared_dataset, prepare_dataset
from velveteen.federation import aggregate_contributions
from velveteen.generations import ActiveModelRegistry, model_identity
from velveteen.holochain_bridge import HolochainClient
from velveteen.identity import create_identity
from velveteen.peer_transport import _profile_map
from velveteen.server import ModelRuntime
from velveteen.synchronization import RoundPolicy, SyncPolicy


def wait(description, predicate, timeout=1800):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            value = predicate()
        except (RuntimeError, TimeoutError) as exc:
            if not isinstance(exc, TimeoutError) and "timed out" not in str(exc):
                raise
            value = None
        if value:
            return value
        time.sleep(2)
    raise TimeoutError(description)


def dataset(root, label):
    path = root / label
    source = path.with_suffix(".txt")
    if label == "evaluation":
        paragraphs = [f"Logbook entry {i}. From the headland we saw a single light. The captain turned "
                      f"our ship towards the harbour and the crew reached shelter before dawn on day {i}."
                      for i in range(12)]
    else:
        paragraphs = [f"{label} lesson {i}. A beacon signals a route through the harbour. "
                      f"The keeper lights the beacon when the ships come home. "
                      f"Ships follow the light towards shelter, and the keeper records the arrival in book {i}."
                      for i in range(12)]
    source.write_text("\n\n".join(paragraphs))
    prepare_dataset(source, path, f"Original harbour lesson fixture: {label}", "CC0-1.0")
    return path


class Node:
    def __init__(self, path, port, seed, *, reserved=None):
        self.path = path
        self.port = port
        (path / "conductors").mkdir(parents=True)
        self.log = (path / "service.log").open("a")
        self.registry = ActiveModelRegistry(path / "active.json")
        self.key = path / "agent"
        self.token = path / "token"
        if reserved:
            from velveteen.identity import load_identity, public_key_bytes, agent_id_from_public_key
            self.key = reserved
            self.agent = agent_id_from_public_key(public_key_bytes(load_identity(reserved)))
        else:
            self.agent = create_identity(self.key)["agent_id"]
        self.args = ["--admin-url", f"ws://127.0.0.1:{port}", "--app-url", f"ws://127.0.0.1:{port+1}",
                     "--app-token-file", str(self.token)]
        self.service = None
        self.fault_listener = None
        self.conductor = start_sandbox_process(sandbox_command(path, network_seed=seed, admin=port, app=port+1),
                                               path, self.log)
        try:
            wait_for_port(self.conductor, port)
            issue_token(self.token, admin=port, app=port+1)
            join_peer(self.key, self.token, admin=port, app=port+1)
        except BaseException:
            self.close()
            raise
        self.client = HolochainClient(admin_url=self.args[1], app_url=self.args[3], token_file=self.token)
        self.training = dataset(path, path.name + "-lessons")

    def start(self, policy, limit, evaluation=None):
        target = self.path / "policy.json"
        target.write_text(json.dumps(policy.export()))
        cmd = [sys.executable, "-m", "velveteen", "peer", "run", *self.args, "--identity", str(self.key),
               "--active-registry", str(self.registry.path), "--sync-policy", str(target),
               "--sync-dir", str(self.path / "cache"), "--shared-dir", str(self.path / "shared"),
               "--incoming-dir", str(self.path / "incoming"), "--network-status-file", str(self.path / "network.json"),
               "--learning-root", str(self.path / "rounds"), "--learning-dataset", str(self.training),
               "--learning-threads", "1", "--learning-cooldown", "15", "--learning-rounds", str(limit),
               "--poll-interval", "15"]
        if evaluation:
            cmd.extend(["--learning-evaluation", str(evaluation)])
        self.service = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=self.log, stderr=subprocess.STDOUT,
                                        start_new_session=True)

    def state(self, generation):
        if self.service is not None and self.service.poll() is not None:
            raise RuntimeError(f"{self.path.name} peer exited. See {self.log.name}")
        if self.registry.path.exists():
            state = self.registry.read()
            if state["active"]["generation"] >= generation:
                return state
        return None

    def stop(self):
        if self.service and self.service.poll() is None:
            os.killpg(self.service.pid, signal.SIGINT)
            try:
                self.service.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(self.service.pid, signal.SIGKILL)
                self.service.wait()
        self.service = None

    def disconnect(self):
        self.stop()
        stop_sandbox_conductor(self.conductor, self.path)
        self.conductor = None

    def reconnect(self):
        self.conductor = start_sandbox_process(
            ["hc", "sandbox", "--piped", f"--force-admin-ports={self.port}", "run", "--all"], self.path, self.log)
        wait_for_port(self.conductor, self.port)
        issue_token(self.token, replace=True, admin=self.port, app=self.port + 1)
        from velveteen.peer_transport import peer_registration_status
        restored = peer_registration_status(identity_path=self.key, holochain=self.client)
        assert restored["status"] == "connected" and restored["agent_id"] == self.agent

    def close(self):
        if self.fault_listener and self.fault_listener.poll() is None:
            self.fault_listener.terminate()
        self.stop()
        if self.conductor is not None:
            stop_sandbox_conductor(self.conductor, self.path)
        self.log.close()


def record_progress(validator, output):
    """Keep signed evidence through the last activation even if a later phase fails."""
    if not validator.registry.path.is_file():
        return
    state = validator.registry.read()
    history = [{"manifest": entry["manifest"], "approvals": entry["approvals"]} for entry in state["history"]]
    audit = {}
    for path in (validator.path / "rounds").glob("*/evaluations.json"):
        entries = json.loads(path.read_text())["entries"]
        audit["sha256:" + path.parent.name] = {
            cid: {key: entry[key] for key in ("agent", "contribution_id", "status", "losses") if key in entry}
            for cid, entry in entries.items()}
        for cid, entry in entries.items():
            if "reason" in entry:
                # Do not publish filesystem errors, peer logs, tokens or local paths.
                reason = entry["reason"].lower()
                audit["sha256:" + path.parent.name][cid]["reason_category"] = next(
                    (label for label in ("multiple distinct", "holdout", "timestamp", "hash", "different base",
                                         "inventory", "intersection", "round close", "unavailable", "limit",
                                         "expired", "norm", "incompatible") if label in reason), "other")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.with_name("dynamic-progress.json").write_text(json.dumps({
        "validator": validator.agent, "generations": history, "rounds": audit,
        "active_model": state["active"]["model_id"]}, indent=2))


def run(root, port, side, seed, output):
    nodes = []
    def add(name, offset):
        node = Node(root / (side + "-" + name), port + offset, seed)
        nodes.append(node)
        return node

    try:
        validator = add("validator", 0)
        def two_members():
            peers = _profile_map(validator.client.list_peer_profiles())
            return set(peers) if len(peers) == 2 and validator.agent in peers else None
        members = wait("both validator enrollments", two_members, 600)
        holdout = dataset(root, "evaluation")
        state = validator.registry.initialize(REPO_ROOT / "artifacts/seed-run", members,
                    [load_prepared_dataset(holdout).manifest["dataset_id"]], round_policy=RoundPolicy(collection_seconds=150))
        policy = SyncPolicy.from_registry(state)
        validator.start(policy, 3, holdout)
        wait("three approved learning rounds", lambda: validator.state(3))
        print("Three automatically approved rounds", flush=True)
        # Both validators wait at the same signed parent; the new nodes have no
        # registry, seed checkpoint, local generation history or update bundles.
        def join_contributor(generation):
            node = add("contributor", 2)
            assert not node.registry.path.exists()
            node.start(policy, 0)
            active = wait("new contributor synchronized", lambda: node.state(generation))["active"]
            assert active["model_id"] == validator.registry.read()["active"]["model_id"]
            runtime = ModelRuntime.load(Path(active["run"]))
            runtime.generate("The beacon", max_new_tokens=1, temperature=1, top_k=1, top_p=1, seed=17)
            wait("automatic publication after join", lambda: (node.path / "rounds" /
                 active["model_id"][7:] / "published").exists())
            return node

        def advance(limit, external_count):
            parent = validator.registry.read()["active"]["model_id"]
            # At a staged join, restarting on the DHT announcement alone kills
            # in-flight Holochain transfers. Wait for the real inbox to commit
            # the signed bundles. This does not bypass either validator's gate.
            def downloaded():
                return len({row["contribution"]["agent_id"] for row in validator.client.list_contributions(parent)
                            if (validator.path / "shared" / row["contribution"]["contribution_id"][7:]).is_dir()}
                           - members) >= external_count
            wait("validator retrieves external updates before the staged restart", downloaded)
            validator.stop()
            validator.start(policy, limit, holdout)
            result = wait(f"autonomous learning through generation {limit}", lambda: validator.state(limit))
            record_progress(validator, output)
            print(f"Validator activated V{limit} {result['active']['model_id']}", flush=True)
            print("Incorporated", [len(e["manifest"]["contributors"]) for e in result["history"]], flush=True)
            return result

        contributor = join_contributor(3) if side == "first" else None
        state = advance(4, 1)
        v4 = state["history"][3]
        ids = {row["agent_id"]: row["contribution_id"] for row in v4["manifest"]["contributors"]}
        assert len(ids) == 3 and members <= ids.keys(), ids
        third, = set(ids) - members
        observations = {}
        if contributor:
            observed = wait("external participant activates V4", lambda: contributor.state(4))
            observations[4] = observed["active"]["weight_hash"]
            assert third == contributor.agent and observed["active"]["weight_hash"] == v4["model"]["weight_hash"]
        counter = root / "without-third"
        base = state["history"][2]["model"]
        aggregate_contributions(base_run=Path(base["run"]), contribution_dirs=[
            validator.path / "shared" / ids[agent][7:] for agent in sorted(members)], trusted_agent_ids=members,
            evaluation_dataset_dir=holdout, output_dir=counter, max_regression=0, network_parent_id=base["model_id"])
        without = model_identity(counter, base["model_id"])["weight_hash"]
        assert without != v4["model"]["weight_hash"]
        print("V4 includes the third participant and has different weights from the counterfactual", flush=True)
        if side == "second":
            contributor = join_contributor(4)
        state = advance(5, 2)
        assert len(state["history"][4]["manifest"]["contributors"]) == 4
        observed = wait("contributor activates V5", lambda: contributor.state(5))
        observations[5] = observed["active"]["weight_hash"]
        assert observations[5] == state["active"]["weight_hash"]
        if side == "second":
            contributor.disconnect()
        # The fourth node misses two activations while the first external participant
        # trains in every round. No participant IDs or trust files are changed.
        state = advance(7, 1)
        if side == "second":
            contributor.reconnect()
            contributor.start(policy, 0)
        observed = wait("contributor catches up to V7", lambda: contributor.state(7))
        assert observed["active"]["model_id"] == state["active"]["model_id"]
        observations[7] = observed["active"]["weight_hash"]
        state = advance(8, 2)
        observed = wait("all participants converge at V8", lambda: contributor.state(8))
        assert observed["active"]["weight_hash"] == state["active"]["weight_hash"]
        observations[8] = observed["active"]["weight_hash"]
        history = state["history"]
        for index in ([3, 4, 5, 6, 7] if side == "first" else [4, 7]):
            assert contributor.agent in {r["agent_id"] for r in history[index]["manifest"]["contributors"]}, index
        # Phase F uses independently enrolled test authors. Both validators continue to use
        # their original policy and normal inbox, DHT discovery and evaluation code paths.
        parent = state["active"]
        established = {row["agent_id"] for row in history[-1]["manifest"]["contributors"]}
        assert len(established) == 4 and members <= established
        wait("both external contributors activated V8 and published", lambda: established - members <= {
            r["contribution"]["agent_id"] for r in validator.client.list_contributions(parent["model_id"])})
        validator.stop()
        faults = {}
        stopped = threading.Event()
        for index, kind in enumerate(("harmful", "duplicate", "stale") if side == "first" else ("expired", "corrupt")):
            fixture = add(kind, 4 + 2 * index)
            faults[kind] = submit_fault(fixture, parent, kind, members, stopped, wait)
            print(f"Announced {kind} update fixture", flush=True)
        def indexed_faults():
            records = validator.client.list_contributions(parent["model_id"])
            # Ignore all four established V8 participants while waiting for the test authors.
            outsiders = [r["contribution"] for r in records if r["contribution"]["agent_id"] not in established]
            return len({r["agent_id"] for r in outsiders}) == 5 and len({r["contribution_id"] for r in outsiders}) == 6
        wait("all six negative test announcements visible on both hosts", indexed_faults)
        validator.start(policy, 9, holdout)
        final = wait("legitimate V9 survives invalid submissions", lambda: validator.state(9))
        expected = {"harmful": "holdout", "duplicate": "multiple distinct",
                    "expired": "timestamp", "corrupt": "hash", "stale": "different base checkpoint"}
        bad_entries = json.loads((validator.path / "rounds" / parent["model_id"][7:] /
                                  "evaluations.json").read_text())["entries"]
        excluded = {cid: result for cid, result in bad_entries.items() if result["status"] in {"excluded", "rejected"}}
        included = {r["agent_id"] for r in final["history"][-1]["manifest"]["contributors"]}
        assert members <= included
        for kind, ids in faults.items():
            for cid in ids:
                assert expected[kind] in excluded[cid]["reason"].lower(), (kind, cid, excluded)
        ninth = wait("contributor activates V9", lambda: contributor.state(9))
        observations[9] = ninth["active"]["weight_hash"]
        assert observations[9] == final["active"]["weight_hash"]
        stopped.set()
        report = {"platform": platform.platform(), "validator": validator.agent, "contributor": contributor.agent,
                  "contributor_activated_weights": observations, "phase_f_approvals": final["history"][-1]["approvals"],
                  "faults": faults, "excluded": excluded, "phase_f_approved": final["history"][-1]["manifest"],
                  "third_contributor": third, "v4_without_contributor": without, "v4_with_contributor": v4["model"]["weight_hash"],
                  "observer_final": observed["active"]["model_id"],
                  "generations": [{"manifest": e["manifest"], "approvals": e["approvals"]} for e in history]}
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_text(json.dumps(report, indent=2))
        print("Verified external update influence and activation through V9", flush=True)
    finally:
        try:
            if nodes:
                record_progress(nodes[0], output)
        finally:
            for node in reversed(nodes):
                node.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--side", choices=["first", "second"], required=True)
    parser.add_argument("--port", type=int, default=19080)
    parser.add_argument("--output", type=Path, default=Path("artifacts/dynamic-rounds.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    directory = Path(tempfile.mkdtemp(prefix="velveteen-rounds-" + args.side + "-"))
    print(f"Disposable network resources: {directory}", flush=True)
    run(directory, args.port, args.side, os.environ["VELVETEEN_E2E_NETWORK_SEED"], args.output)
