"""Private two-conductor drill for the original transfer hApp. No live pilot inputs."""
from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from run_native_peer_exchange import (
    LEARNING_HAPP, REPO_ROOT, sandbox_command, sandbox_conductor_pids, start_sandbox_process,
    stop_process, stop_sandbox_conductor, wait_for_port,
)
from velveteen.checkpoint import file_sha256, save_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import canonical_json, load_prepared_dataset, prepare_dataset, sha256_bytes
from velveteen.generations import model_identity
from velveteen.holochain_bridge import HolochainClient, issue_app_token
from velveteen.identity import create_identity
from velveteen.learning_control import LearningControl, locked
from velveteen.model import VelveteenLM
from velveteen.peer_transport import register_peer_identity
from velveteen.pilot import configured_head, enroll, prepare
from velveteen.server import LocalHTTPServer
from velveteen.synchronization import RoundPolicy, SyncPolicy
from velveteen.tokenizer import ByteBPETokenizer

HAPP = REPO_ROOT / "holochain/happ/velveteen_network.happ"


def port():
    with socket.socket() as test:
        test.bind(("127.0.0.1", 0))
        return test.getsockname()[1]


def fixture(run):
    torch.manual_seed(127)
    torch.set_num_threads(1)
    ids = []
    for name, start in (("train", 1), ("holdout", 501)):
        raw = run / f"{name}.txt"
        raw.write_text("\n\n".join(f"Story {n}. " + "A ship sails into the harbour. The gulls return to the port. " * 6
                                   for n in range(start, start + 80)))
        ids.append(prepare_dataset(raw, run / name, f"Synthetic {name} example", "CC0-1.0")["dataset_id"])
    tok = ByteBPETokenizer.train(load_prepared_dataset(run / "train").train_documents, vocab_size=300)
    config = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=1, n_heads=2, context_length=16)
    seed = run / "seed"
    tok.save(seed / "tokenizer.json")
    model = VelveteenLM(config)
    save_checkpoint(seed, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, config, {},
                    tok.tokenizer_id, ids[0], ids[0], {}, [])
    return seed, ids[1]


def verify_training(head, policy, observed):
    """Check weight changes and actual signed local work in addition to the model IDs."""
    state = head.read()
    chain = state["history"]
    assert policy.verify_chain(chain)["model_id"] == observed[-1]
    assert [policy.seed["model_id"], *(event["model"]["model_id"] for event in chain)] == observed
    hashes = {policy.seed["weight_hash"]}
    losses = []
    for event in chain:
        manifest = event["manifest"]
        parent = manifest["parent_model_id"]
        local = head.path.parent / "rounds" / parent[7:] / "local-update" / "manifest.json"
        signed = json.loads(local.read_text())
        assert signed["parent_checkpoint_id"] == parent
        assert {"agent_id": signed["agent_id"], "contribution_id": signed["contribution_id"]} in manifest["contributors"]
        assert len(event["approvals"]) == len(manifest["contributors"]) == 2
        assert manifest["weight_hash"] not in hashes
        hashes.add(manifest["weight_hash"])
        losses.append(round(event["approvals"][0]["losses"][0]["candidate_loss"], 6))
    return losses


def run_drill(kitsune, generations):
    if file_sha256(HAPP) != "09d49f70a66ae6ce7bc0845693950b565d099b0398868374b75eb18ee1525d7c":
        raise ValueError("use the original transfer hApp for this drill")
    os.umask(0o077)
    work = REPO_ROOT / "work"
    work.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="pilot-approval-", dir=work))
    print("Private lab", run.name, flush=True)
    seed, holdout = fixture(run)
    homes = [run / name for name in ("left", "right")]
    for home in homes:
        (home / "conductors").mkdir(parents=True)
    agents = [create_identity(home / "key")["agent_id"] for home in homes]
    anchor = {**model_identity(seed), "generation": 0}
    del anchor["checkpoint_id"]
    policy = SyncPolicy(anchor, frozenset(agents), (holdout,), RoundPolicy(collection_seconds=15))
    raw = canonical_json(policy.export())
    pin = "sha256:" + sha256_bytes(raw)
    (run / "policy.json").write_bytes(raw)
    network = "private-approval-" + secrets.token_hex(24)
    bootstrap = port()
    uri = f"http://127.0.0.1:{bootstrap}/"
    peers, servers, controls = [], [], []
    with ExitStack() as stack:
        log = stack.enter_context((run / "private.log").open("x"))
        kit = subprocess.Popen([str(kitsune.resolve()), str(bootstrap)], cwd=run, stdout=log, stderr=log)
        stack.callback(stop_process, kit)
        wait_for_port(kit, bootstrap, 20)
        for home in homes:
            admin, app = port(), port()
            cmd = sandbox_command(home, network_seed=network, admin=admin, app=app)
            cmd[cmd.index(str(LEARNING_HAPP)):] = [str(HAPP), "network", "--bootstrap", uri, "quic", uri]
            conductor = start_sandbox_process(cmd, home, log)
            stack.callback(stop_sandbox_conductor, conductor, home)
            wait_for_port(conductor, admin, 100)
            admin_url, app_url = f"ws://127.0.0.1:{admin}", f"ws://127.0.0.1:{app}"
            token = home / "token"
            issue_app_token(admin_url=admin_url, app_id="velveteen_network", app_port=app, output_path=token)
            client = HolochainClient(admin_url=admin_url, app_url=app_url, token_file=token)
            stack.callback(client.close)
            register_peer_identity(identity_path=home / "key", holochain=client)
            status = home / "network.json"
            assert prepare(status, seed)["status"] == "waiting_for_policy"
            head = configured_head(status, seed)
            dashboard = LocalHTTPServer(0, None, status, model_registry=head)
            stack.callback(dashboard.server_close)
            servers.append(dashboard)
            assert dashboard.pilot_snapshot()[1]["status"] == "waiting_for_policy"
            enroll(status, seed, run / "policy.json", pin, home / "key", run / "train",
                   [run / "holdout"], 10, 1)
            assert dashboard.pilot_snapshot()[1]["status"] == "seed"
            control = LearningControl(head.path)
            controls.append(control)
            assert control.is_set()
            peer_log = stack.enter_context((home / "peer.log").open("x"))
            peer = subprocess.Popen([
                sys.executable, "-u", "-m", "velveteen", "peer", "run", "--base-run", str(seed),
                "--identity", str(home / "key"), "--network-status-file", str(status),
                "--app-token-file", str(token), "--admin-url", admin_url, "--app-url", app_url,
                "--shared-dir", str(home / "shared"), "--incoming-dir", str(home / "incoming"),
                "--poll-interval", "15", "--open-network",
            ], cwd=home, stdout=peer_log, stderr=peer_log)
            peers.append(peer)
            stack.callback(stop_process, peer)
        start = time.monotonic()
        previous = None
        enabled = False
        observed = [[], []]
        while time.monotonic() - start < 600:
            if any(peer.poll() is not None for peer in peers):
                raise RuntimeError("private peer exited")
            if not enabled and all(locked(control.owner) for control in controls):
                for control, agent in zip(controls, agents, strict=True):
                    control.set(True, agent)
                enabled = True
            results = []
            for index, (control, dashboard) in enumerate(zip(controls, servers, strict=True)):
                model, selected = dashboard.pilot_snapshot()
                gen = selected["generation"]
                phase = control.job()["phase"]
                assert selected["status"] in {"seed", "approved"}
                if gen == len(observed[index]):
                    model.generate_chat([{"role": "user", "content": "Hello"}], max_new_tokens=3,
                                        temperature=0.8, top_k=8, top_p=1.0, seed=9)
                    assert model.metadata["checkpoint_id"] == selected["checkpoint_id"]
                    observed[index].append(selected["model_id"])
                results.append((gen, phase))
            if results != previous:
                print(round(time.monotonic() - start), results, flush=True)
                previous = results
            if min(len(seen) for seen in observed) > generations:
                break
            time.sleep(1)
        else:
            raise TimeoutError("pilot did not produce the requested approved generations")
        for control, agent in zip(controls, agents, strict=True):
            control.set(False, agent, control.current()["id"])
            assert control.is_set()
        assert observed[0] == observed[1] and len(set(observed[0])) == generations + 1
        for dashboard in servers:
            print("Synthetic holdout losses", verify_training(dashboard.model_registry, policy, observed[0]))
        print("Verified both chat runtimes from seed through generation", generations, flush=True)
    assert not any(sandbox_conductor_pids(home) for home in homes) and kit.poll() is not None
    print("Private pilot stopped", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-kitsune", required=True, type=Path)
    parser.add_argument("--generations", type=int, default=2, choices=range(1, 4))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run the drill with assertions enabled")
    run_drill(args.local_kitsune, args.generations)
