"""Private three-conductor model-parallel drill on the pinned synchronization hApp.

Run with the staged Python, --payload pointing at the installed runtime directory
and --kitsune pointing at the built scripts/ci/local-kitsune executable. The two
worker processes start empty. Neither receives a path to the training run.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import queue
import secrets
import signal
import subprocess
import sys
import tempfile
from threading import Event
import time

from run_native_peer_exchange import LEARNING_HAPP_SHA256, stop_process, wait_for_port

POOL_BUDGET = 320 * 1024  # Fits the five-block starter on one computer, but not six blocks.
BUDGET = 256 * 1024  # Resident parameter bytes, smaller than the complete decoder.
LR = 0.01
BLOCKS = 5
SCRIPT = Path(__file__).resolve()


def synthetic_material(home):
    from velveteen.dataset import load_prepared_dataset, prepare_dataset
    from velveteen.tokenizer import ByteBPETokenizer

    raw = home / "stories.txt"
    raw.write_text("\n\n".join(f"Story {n}. " + "A ship sails into the harbour. The gulls return to the port. " * 4
                               for n in range(80)))
    prepare_dataset(raw, home / "dataset", "Synthetic harbour stories", "CC0-1.0")
    dataset = load_prepared_dataset(home / "dataset")
    tok = ByteBPETokenizer.train(dataset.train_documents, vocab_size=300)
    return dataset, tok


def reference(home):
    """Run before the native test in a separate process on the initiator only."""
    import torch
    from safetensors.torch import save_file
    from velveteen.config import ModelConfig, TrainingConfig
    from velveteen.model import VelveteenLM
    from velveteen.training import Trainer

    torch.manual_seed(127)
    torch.set_num_threads(1)
    dataset, tok = synthetic_material(home)
    tok.save(home / "run/tokenizer.json")
    config = ModelConfig(vocab_size=tok.vocab_size, d_model=32, n_layers=BLOCKS, n_heads=2, context_length=16)
    model = VelveteenLM(config)
    options = TrainingConfig(steps=5, batch_size=2, eval_batches=1, num_threads=1)
    result = Trainer(model, dataset, tok, home / "run", options).run()
    assert result["step"] == 5
    assert model.parameter_count() * 4 > BUDGET
    model.eval()
    model.zero_grad(set_to_none=True)
    stream = tok.encode_documents(dataset.train_documents)
    ids = torch.tensor([stream[:16]])
    targets = torch.tensor([stream[1:17]])
    probe = torch.tensor([tok.encode_documents(dataset.validation_documents)[:16]])
    before = model(probe).detach()
    loss = torch.nn.functional.cross_entropy(model(ids).flatten(0, 1), targets.flatten())
    loss.backward()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(parameter.grad, alpha=-LR)
        after = model(probe)
    assert not torch.allclose(before, after)
    save_file(dict(ids=ids, targets=targets, probe=probe, before=before, after=after,
                   loss=loss.detach()), home / "reference.safetensors")


@contextmanager
def conductor(home, seed, uri):
    """Own only direct children with absolute paths in this new private sandbox."""
    import runtime
    from velveteen.holochain_bridge import issue_app_token

    home.mkdir(mode=0o700)
    node = runtime.Runtime(home, queue.SimpleQueue())
    node.env.update(HOME=str(home), TMPDIR=str(home))
    node.network.mkdir(mode=0o700)
    tools = runtime.PAYLOAD / "bin"
    secret = secrets.token_hex(32).encode("ascii")
    try:
        # Install once without --run. No desktop peer, dashboard or seed model.
        node.spawn([tools / "hc", "sandbox", "--piped", "--holochain-path", tools / "holochain",
                    "generate", "--app-id", runtime.APP, "--network-seed", seed,
                    "--root", node.network, "--directories", "local", "--in-process-lair",
                    runtime.PAYLOAD / "holochain/happ/velveteen_sync.happ",
                    "network", "--bootstrap", uri, "quic", uri], secret=secret)
        sandbox = node.network / "local"
        config = sandbox / "conductor-config.yaml"
        assert (home / ".hc").read_text().splitlines() == [str(sandbox)]
        assert config.resolve() == config and config.is_file()
        # Holochain's SweetConductor timings, scoped to this disposable config.
        original = config.read_text()
        assert original.count("  advanced:\n") == 1
        config.write_text(original.replace("  advanced:\n", """  advanced:
    k2Gossip:
      initiateIntervalMs: 1000
      initiateJitterMs: 100
      minInitiateIntervalMs: 1000
      roundTimeoutMs: 10000
"""))
        admin = int(node.spawn(
            [tools / "holochain", "--piped", "--structured=Log", "--config-path", config],
            marker=rb"^###ADMIN_PORT:(\d{1,5})###$", secret=secret,
        ))
        app = runtime.available_port()
        assert 1 <= admin <= 65535 and admin != app
        issue_app_token(admin_url=f"ws://127.0.0.1:{admin}", app_id=runtime.APP,
                        app_port=app, output_path=node.network / "app.token")
        print(f"Started private conductor for {home.name}.", flush=True)
        yield node, admin, app
    finally:
        children = tuple(node.children)
        node.close()
        assert all(child.poll() is not None for child in children), "private process did not stop"


@contextmanager
def participant(home, admin, app, *, pool_seed=None):
    import torch
    from velveteen.holochain_bridge import HolochainClient
    from velveteen.identity import create_identity
    from velveteen.parallel_wire import Wire
    from velveteen.parallel_worker import Worker
    from velveteen.peer_transport import register_peer_identity

    class MeasuredWire(Wire):
        def call(self, agent_id, op, meta, data=b"", **options):
            try:
                reply = super().call(agent_id, op, meta, data, **options)
            except Exception:
                self.failed.add(agent_id)
                raise
            self.calls[agent_id, op] += 1
            return reply

    torch.set_num_threads(1)
    identity = home / "identity.ed25519"
    with ExitStack() as stack:
        client = HolochainClient(admin_url=f"ws://127.0.0.1:{admin}", app_url=f"ws://127.0.0.1:{app}",
                                 token_file=home / "holochain/app.token", checkpoint_sync=True)
        stack.callback(client.close)
        if pool_seed is None:
            create_identity(identity)
            register_peer_identity(identity_path=identity, holochain=client)
            service = Worker(home / "shards", BUDGET, allow_training=True)
        else:
            # Reopen the same installation, signing key and profile after the first drill.
            from velveteen.parallel_pool import Pool
            worker = Worker(home / "pool-shards", POOL_BUDGET, allow_training=True)
            service = Pool(home / "pool", identity, worker, pool_seed, None)
        wire = MeasuredWire(client, identity, service.handle)
        wire.calls, wire.failed = Counter(), set()
        stack.callback(wire.close)
        if pool_seed is not None:
            service.connect(wire)
            stack.callback(service.close)
        wire.start()
        yield service, wire


def serve(home, admin, app):
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with participant(home, admin, app) as (_, wire):
        while not stop.wait(2):
            # Registration and discovery are independent on each conductor.
            if len(wire.refresh()) == 3:
                stop.wait()
                return


@contextmanager
def worker_process(installation, role="_worker"):
    node, admin, app = installation
    child = subprocess.Popen([sys.executable, SCRIPT, role, str(admin), str(app)],
                             cwd=node.data, env=node.env, start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    try:
        yield child
    finally:
        stop_process(child)
        assert child.poll() is not None


def guest(home, admin, app):
    # The desktop guest needs a compatible tokenizer, never the host's checkpoint.
    _, tok = synthetic_material(home)
    seed = home / "vocabulary"
    tok.save(seed / "tokenizer.json")
    with participant(home, admin, app, pool_seed=seed) as (pool, wire):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            pool.refresh(wire.refresh())
            if pool.role == "available" and pool.offers:
                assert len(pool.offers) == 1
                pool.post("/api/pool/join", {"host": pool.offers[0], "consent": True})
            if pool.role == "joined" and wire.agent_id in pool.model["assigned_bytes"]:
                assert pool.model["layers"] == BLOCKS + 1 and 0 < pool.worker.current_bytes <= POOL_BUDGET
                reply = pool.post("/api/chat", {"prompt": "A ship sails into the harbour", "max_new_tokens": 3})
                assert reply["text"] and wire.calls[pool.host, "predict"] == 3
                return
            time.sleep(1)
        raise TimeoutError("guest did not discover a host and receive an assignment")


def desktop(initiator, survivor):
    node, admin, app = initiator
    with participant(node.data, admin, app, pool_seed=node.data / "withheld") as (pool, wire):
        start = pool.post("/api/pool/start", {})
        assert start["role"] == "host" and start["model"]["layers"] == BLOCKS
        assert set(start["model"]["assigned_bytes"]) == {wire.agent_id}
        print("Started a solo desktop pool. Waiting for the guest to discover it.", flush=True)
        with worker_process(survivor, "_guest") as child:
            deadline = time.monotonic() + 240
            while child.poll() is None and time.monotonic() < deadline:
                # The guest releases its lease on exit. Finish this test at the
                # joined assignment, before a later membership change.
                if len(pool.model["assigned_bytes"]) == 1:
                    pool.refresh(wire.refresh())
                time.sleep(1)
            if child.poll() is None:
                raise TimeoutError("guest did not complete its chat")
            assert child.returncode == 0, "guest failed its desktop checks"
        model = pool.status()["model"]
        assert model["layers"] == BLOCKS + 1 and model["weight_bytes"] > POOL_BUDGET
        assert len(model["assigned_bytes"]) == 2 and max(model["assigned_bytes"].values()) <= POOL_BUDGET
        assert any(op == "forward" for _, op in wire.calls)
        print(json.dumps(dict(guest_chat=True, layers_before=BLOCKS, layers_after=model["layers"],
                              pool_bytes=model["weight_bytes"], assigned=sorted(model["assigned_bytes"].values()))),
              flush=True)


def discover(wire, children):
    deadline = time.monotonic() + 420
    seen = 0
    while time.monotonic() < deadline:
        if any(child.poll() is not None for child in children):
            raise RuntimeError("private worker exited during discovery")
        try:
            agents = set(wire.refresh())
            if len(agents) > seen:
                seen = len(agents)
                print(f"Verified {seen} of 3 signed profiles.", flush=True)
            if len(agents) == 3 and wire.agent_id in agents:
                remote_ids = agents - {wire.agent_id}
                for agent in remote_ids:
                    info, data = wire.call(agent, "capacity", {})
                    assert not data and info["training"] and info["budget"] == BUDGET and not info["resident"]
                return remote_ids
        except (RuntimeError, TimeoutError):
            # A profile can be visible before the other node sees ours.
            pass
        time.sleep(2)
    raise TimeoutError("two empty authenticated workers did not become ready")


def verify_split(description, worker, wire, remote_ids):
    weights, placements = description["weights"], description["placements"]
    assert len(placements) == len(weights) == BLOCKS + 1 and sum(weights) > BUDGET
    assert placements[0][0] == wire.agent_id
    agents = remote_ids | {wire.agent_id}
    assert {row[0] for row in placements} == agents
    assert all(len(set(row)) == len(row) == 2 for row in placements)
    resident = {a: wire.call(a, "capacity", {})[0]["resident"] for a in remote_ids}
    resident[wire.agent_id] = worker.current_bytes
    for agent, size in resident.items():
        assigned = sum(w for w, row in zip(weights, placements, strict=True) if agent in row)
        assert 0 < size == assigned <= BUDGET
    assert sum(resident.values()) == 2 * sum(weights)
    print(json.dumps(dict(stages=len(weights), copies=2, model_bytes=sum(weights), budget_bytes=BUDGET,
                          resident_bytes=sorted(resident.values()))), flush=True)


def exercise(initiator, second, root, seed, uri):
    import torch
    from safetensors.torch import load_file
    from velveteen.model_parallel import Pipeline

    node, admin, app = initiator
    home = node.data
    expected = load_file(home / "reference.safetensors")
    with ExitStack() as stack:
        worker, wire = stack.enter_context(participant(home, admin, app))
        survivor = stack.enter_context(worker_process(second))
        with conductor(root / "worker-b", seed, uri) as third, worker_process(third) as retiring:
            print("Waiting for two signed worker profiles on private Holochain.", flush=True)
            wire.timeout, wire.retries = 5, 0
            peers = discover(wire, (survivor, retiring))
            print("Both empty workers confirmed their training and memory settings.", flush=True)
            wire.calls.clear()
            wire.timeout, wire.retries = 90, 2
            pipeline = Pipeline(home / "pipeline", node.identity, worker, wire, copies=2)
            stack.callback(pipeline.close)
            pipeline.import_run(home / "run")
            # All subsequent work, including recovery, uses the distributed shards.
            (home / "run").rename(home / "withheld")
            state = pipeline.describe()
            assert state["generation"] == 0
            verify_split(state, worker, wire, peers)
            before = pipeline.logits(expected["probe"])
            torch.testing.assert_close(before, expected["before"], rtol=1e-5, atol=1e-6)
            assert all(wire.calls[a, "forward"] > 0 for a in peers)
            loss = pipeline.train_step(expected["ids"], expected["targets"], lr=LR)
            assert math.isclose(loss, expected["loss"].item(), rel_tol=1e-6, abs_tol=1e-6)
            assert all(wire.calls[a, "backward"] > 0 for a in peers)
            trained = pipeline.describe()
            assert trained["generation"] == 1 and trained["model_id"] != state["model_id"]
            after = pipeline.logits(expected["probe"])
            torch.testing.assert_close(after, expected["after"], rtol=1e-5, atol=1e-6)
            totals = Counter()
            for (_, op), count in wire.calls.items():
                totals[op] += count
            print(json.dumps(dict(loss=loss, max_error_before=(before - expected["before"]).abs().max().item(),
                                  max_error_after=(after - expected["after"]).abs().max().item(),
                                  remote_calls=totals)), flush=True)
            grown = pipeline.grow(1)
            assert grown["generation"] == 1 and grown["model_id"] != trained["model_id"]
            assert grown["digests"][:-1] == trained["digests"]
            assert len(grown["placements"]) == BLOCKS + 2 and all(len(row) == 2 for row in grown["placements"])
            assert max(grown["assigned_bytes"].values()) <= BUDGET
            torch.testing.assert_close(pipeline.logits(expected["probe"]), after, rtol=0, atol=0)
            restored = pipeline.rollback()
            assert restored["generation"] == 1 and restored["model_id"] == trained["model_id"]
            assert restored["digests"] == trained["digests"] and pipeline.config.n_layers == BLOCKS
            torch.testing.assert_close(pipeline.logits(expected["probe"]), after, rtol=0, atol=0)
            print(json.dumps(dict(grown_stages=len(grown["weights"]), grown_bytes=grown["weight_bytes"],
                                  rolled_back_stages=len(restored["weights"]), generation=restored["generation"])),
                  flush=True)
        assert retiring.poll() is not None and survivor.poll() is None
        print("One worker and its conductor are offline. Checking the updated replicas.", flush=True)
        # A dead primary can consume its full deadline. Give the surviving
        # route time to reopen the local signing session on a busy CI runner.
        wire.timeout, wire.retries = 30, 1
        wire.failed.clear()
        wire.calls.clear()
        recovered = pipeline.logits(expected["probe"])
        torch.testing.assert_close(recovered, after, rtol=0, atol=0)
        assert len(wire.failed) == 1 and wire.failed < peers
        assert any(wire.calls[a, "forward"] for a in peers - wire.failed)
        assert pipeline.describe()["model_id"] == trained["model_id"]
    print("Verified distributed inference, training, growth, rollback and replica recovery.", flush=True)


def drill(root, seed, uri):
    with conductor(root / "initiator", seed, uri) as initiator:
        node = initiator[0]
        subprocess.run([sys.executable, SCRIPT, "_reference"], cwd=node.data, env=node.env,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True, timeout=180)
        with conductor(root / "worker-a", seed, uri) as second:
            exercise(initiator, second, root, seed, uri)
            desktop(initiator, second)
    print("Verified desktop pool discovery, joining, growth and guest chat. All three conductors stopped.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--kitsune", type=Path, required=True)
    args = parser.parse_args()
    payload = args.payload.resolve()
    sys.path[:0] = [str(payload), str(payload / "src")]
    import runtime

    if runtime.PAYLOAD != payload:
        raise ValueError("use the runtime from the staged installation")
    os.environ["PATH"] = f"{runtime.PAYLOAD / 'bin'}:/usr/bin:/bin"
    if not all(os.access(runtime.PAYLOAD / "bin" / tool, os.X_OK) for tool in ("hc", "holochain", "node")):
        raise ValueError("the staged payload must contain executable hc, holochain and node tools")
    happ = payload / "holochain/happ/velveteen_sync.happ"
    if happ.is_symlink() or sha256(happ.read_bytes()).hexdigest() != LEARNING_HAPP_SHA256:
        raise ValueError("unexpected synchronization hApp")
    with tempfile.TemporaryDirectory(prefix="velveteen-model-parallel-") as directory, ExitStack() as stack:
        root = Path(directory).resolve()
        port = runtime.available_port()
        uri = f"http://127.0.0.1:{port}/"
        kit = subprocess.Popen([args.kitsune.resolve(), str(port)], cwd=root,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stack.callback(stop_process, kit)
        wait_for_port(kit, port, 20)
        drill(root, "private-model-parallel-" + secrets.token_hex(24), uri)


def terminate(signum, _frame):
    # Unwind the active ExitStack even when CI terminates just the supervisor.
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the model-parallel drill with assertions enabled")
    os.umask(0o077)
    signal.signal(signal.SIGTERM, terminate)
    if sys.argv[1:] == ["_reference"]:
        reference(Path.cwd())
    elif len(sys.argv) == 4 and sys.argv[1] == "_guest":
        guest(Path.cwd(), int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "_worker":
        serve(Path.cwd(), int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
