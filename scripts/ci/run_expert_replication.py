"""Private three-conductor drill. Run with the payload's Python and --payload and --kitsune.

Each participant builds its own deterministic synthetic seed, training set and
holdout. Only the original transfer hApp connects their private stores.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import queue
import secrets
import subprocess
import sys
import tempfile
from threading import Event
import time
from types import SimpleNamespace

from run_native_peer_exchange import stop_process, wait_for_port


@contextmanager
def peer(home):
    import runtime
    from run_pilot_chat import fixture
    from velveteen.evolution import Evolution
    from velveteen.holochain_bridge import HolochainClient

    class LabRuntime(runtime.Runtime):
        def spawn(self, args, **options):
            # Use the same private Kitsune discovery and gossip intervals as
            # the shared desktop drill. A late install must discover both the
            # author's profile and the signed offer after that author is gone.
            if "--config-path" in args:
                from run_model_parallel import configure_gossip
                config = Path(args[args.index("--config-path") + 1])
                assert config == home / "holochain/local/conductor-config.yaml"
                configure_gossip(config)
            if "peer" in args and "run" in args:
                assert "--experts" in args and "--evolution" in args and "--open-network" in args
                args = [*args, "--poll-interval", "15"]
            return super().spawn(args, **options)

    home.mkdir(mode=0o700)
    node = LabRuntime(home, queue.SimpleQueue())
    node.prepare_identity()
    node.seed, _ = fixture(home)
    head = Evolution(node.evolution, node.seed, node.identity, home / "train", [home / "holdout"], experts=True)
    try:
        # The desktop launcher installs the hash-pinned hApp with hc, then starts
        # our conductor as a direct child with an absolute configuration path.
        connection = node.start_network()
        flags = dict(zip(connection[::2], connection[1::2], strict=True))
        client = HolochainClient(admin_url=flags["--admin-url"], app_url=flags["--app-url"],
                                 token_file=flags["--app-token-file"], contribution_session=True)
        try:
            print(f"{home.name} registered a private Holochain profile", flush=True)
            yield SimpleNamespace(head=head, client=client, node=node, shared=flags["--shared-dir"])
        finally:
            client.close()
    finally:
        children = tuple(node.children)
        node.close()
        assert all(child.poll() is not None for child in children), "private process did not stop"


def train_and_publish(author, cancel):
    from velveteen import evolution_exchange, expert_exchange

    head = author.head
    active = head.train(5, 1, cancel)
    assert active and active["weight_hash"] != head.seed["weight_hash"]
    publication = evolution_exchange.publish(head, active, author.shared, author.client, cancel)
    assert publication["transport"] == "holochain-p2p"
    learned = head.experts.learn(None, 20, cancel)
    assert learned and head.experts.summary(active)["local"] == 1
    tensors, evidence = learned
    published = expert_exchange.publish(head, active, tensors, author.shared, author.client, cancel, evidence=evidence)
    print("Author trained and published a signed expert", flush=True)
    assert published["transport"] == "holochain-p2p" and not published["already_published"]
    return published["contribution_id"], tensors


def check_generation(recipient, author):
    """Only the running peers may convey progress. The receiver never starts its reader."""
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        for participant in (recipient, author):
            participant.node.check()
        path = recipient.node.network / "status.json"
        if path.is_file():
            status = json.loads(path.read_bytes())
            if status.get("network_generation") == 1 and status["valid_until_unix_seconds"] > time.time():
                assert status["connected_nodes"] == 2
                assert recipient.head.read()["active"]["generation"] == 0
                print("Idle sharing peer saw published generation 1 while its local model stayed at 0.", flush=True)
                return
        time.sleep(2)
    raise TimeoutError("the idle peer did not receive the signed generation report")


def receive(recipient, source, cancel):
    from velveteen.expert_exchange import Exchange

    exchange = Exchange(recipient.head, recipient.shared)
    deadline = time.monotonic() + 420
    while time.monotonic() < deadline:
        recipient.node.check()
        source.node.check()
        result = exchange.receive(recipient.client, cancel)
        if result is not None:
            return result
        time.sleep(3)
    raise TimeoutError(f"{recipient.node.data.name} did not receive a verified expert")


def verify(recipient, result, author, cid, expected, cancel):
    import torch
    from velveteen import evolution, expert_bank

    manifest, tensors = result
    assert recipient.head.seed["model_id"] == author.head.seed["model_id"]
    assert manifest["contribution_id"] == cid and manifest["agent_id"] == author.head.agent
    assert tensors.keys() == expected.keys() and all(torch.equal(tensors[k], expected[k]) for k in tensors)
    # Replication must leave chat alone until this node's own local gates pass.
    head = recipient.head
    active = head.read()["active"]
    assert active["generation"] == 0 and not head.experts.snapshot(active).members
    model, tokenizer = expert_bank._decoder(active, Path(active["run"]))
    before = evolution._scores(model, tokenizer, head.material()[1], cancel)
    assert head.experts.include(result, cancel)
    restored = expert_bank.ExpertBank(head)
    selected = restored.snapshot(active)
    assert not selected.damaged and len(selected.members) == 1
    assert selected.members[0]["agent"] == author.head.agent and selected.members[0]["order"][1] == cid
    assert evolution._improves(before, selected.scores)
    assert not restored.include(result, cancel), "duplicate revision accepted on replay"
    assert head.read()["active"] == active
    print(json.dumps(dict(recipient=recipient.node.data.name, verified_bytes=manifest["delta_bytes"],
                          loss_before=before[0], loss_after=selected.scores[0])), flush=True)
    return manifest


def drill(root):
    cancel = Event()
    with peer(root / "replica") as replica:
        with peer(root / "author") as author:
            assert author.head.agent != replica.head.agent
            cid, tensors = train_and_publish(author, cancel)
            result = receive(replica, author, cancel)
            check_generation(replica, author)
            first = verify(replica, result, author, cid, tensors, cancel)
        # No directory, identity or conductor for the third participant existed
        # before the author's client, peer process and conductor had all exited.
        print("Author offline. Starting a fresh participant.", flush=True)
        with peer(root / "late") as late:
            assert late.head.agent not in {replica.head.agent, author.head.agent}
            result = receive(late, replica, cancel)
            assert verify(late, result, author, cid, tensors, cancel) == first
    print("Verified expert recovery from a replica after the author went offline.", flush=True)


def main():
    if not __debug__:
        raise RuntimeError("run the replication drill with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--kitsune", type=Path, required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    os.umask(0o077)
    os.environ["PATH"] = f"{payload / 'bin'}:/usr/bin:/bin"
    sys.path[:0] = [str(payload), str(payload / "src")]
    import runtime

    with tempfile.TemporaryDirectory(prefix="velveteen-experts-") as directory, ExitStack() as stack:
        root = Path(directory).resolve()
        port = runtime.available_port()
        uri = f"http://127.0.0.1:{port}/"
        runtime.NETWORK = ("private-experts-" + secrets.token_hex(24), uri, uri)
        kit = subprocess.Popen([args.kitsune.resolve(), str(port)], cwd=root,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stack.callback(stop_process, kit)
        wait_for_port(kit, port, 20)
        drill(root)


if __name__ == "__main__":
    main()
