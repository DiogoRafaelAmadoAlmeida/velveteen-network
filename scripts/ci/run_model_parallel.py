"""Private layer-placement and shared desktop drills on the pinned synchronization hApp.

Run with the staged Python, --payload pointing at the installed runtime directory
and --kitsune pointing at the built scripts/ci/local-kitsune executable. The
first drill starts two empty workers. On another private network, each desktop
independently prepares its own starter, training corpus and disjoint holdout.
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

POOL_BUDGET = 384 * 1024  # Each desktop can recover the expanded model alone.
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


def reference(home, *, compare_step=True):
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
    if not compare_step:
        return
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


def configure_gossip(config):
    # Keep private Kitsune discovery frequent even after a long failover
    # drill. The default bootstrap poll interval can grow to five minutes.
    # These settings apply only to our disposable loopback network.
    original = config.read_text()
    assert original.count("  advanced:\n") == 1
    config.write_text(original.replace("  advanced:\n", """  advanced:
    coreSpace:
      reSignFreqMs: 500
      reSignExpireTimeMs: 1194000
    coreBootstrap:
      backoffMinMs: 1000
      backoffMaxMs: 5000
    k2Gossip:
      initiateIntervalMs: 1000
      initiateJitterMs: 100
      minInitiateIntervalMs: 1000
      roundTimeoutMs: 10000
"""))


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
        configure_gossip(config)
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
def shared_installation(home, seed, uri, *, reopen=False):
    """Use the packaged desktop's installation and token-renewal paths unchanged."""
    import runtime

    class PrivateRuntime(runtime.Runtime):
        def spawn(self, args, **options):
            if "peer" in args and "run" in args:
                raise RuntimeError("another peer service cannot share this listener")
            if "generate" in args:
                assert not reopen and args[args.index("--network-seed") + 1].endswith(seed)
                assert args[-4:] == ["--bootstrap", uri, "quic", uri]
            if "--config-path" in args:
                config = Path(args[args.index("--config-path") + 1])
                assert config == self.network / "local/conductor-config.yaml" and config.resolve() == config
                if not reopen:
                    configure_gossip(config)
            return super().spawn(args, **options)

    home.mkdir(mode=0o700, exist_ok=reopen)
    node = PrivateRuntime(home, queue.SimpleQueue())
    node.select_workspace(parallel=True)
    node.env.update(HOME=str(node.data), TMPDIR=str(node.data))
    if reopen:
        assert node.identity.is_file() and (node.data / ".hc").is_file()
    try:
        node.prepare_identity()
        old = runtime.NETWORK
        try:
            runtime.NETWORK = (seed, uri, uri)
            connection = node.start_network()
        finally:
            runtime.NETWORK = old
        flags = dict(zip(connection[::2], connection[1::2], strict=True))
        assert flags["--app-token-file"] == node.network / "app.token"
        admin, app = (int(flags[k].removeprefix("ws://127.0.0.1:")) for k in ("--admin-url", "--app-url"))
        if not reopen:
            subprocess.run([sys.executable, SCRIPT, "_desktop_fixture"], cwd=node.data, env=node.env,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True, timeout=180)
        yield node, admin, app
    finally:
        children = tuple(node.children)
        node.close()
        assert all(child.poll() is not None for child in children), "private desktop did not stop"


@contextmanager
def participant(home, admin, app, *, shared=False):
    import torch
    from velveteen.holochain_bridge import HolochainClient
    from velveteen.identity import create_identity
    from velveteen.parallel_wire import Wire
    from velveteen.parallel_worker import Worker
    from velveteen.peer_transport import peer_registration_status, register_peer_identity

    class MeasuredWire(Wire):
        def call(self, agent_id, op, meta, data=b"", **options):
            try:
                reply = super().call(agent_id, op, meta, data, **options)
            except Exception:
                self.failed.add(agent_id)
                raise
            self.calls[agent_id, op] += 1
            if op == "shared/record":
                from velveteen.shared_history import unpack_page
                self.calls[agent_id, "history-records"] += (len(unpack_page(reply[1]))
                    if reply[0].get("page") == "zlib-v1" else 1 + reply[1].count(b"\n"))
            return reply

    torch.set_num_threads(1)
    identity = home / "identity.ed25519"
    with ExitStack() as stack:
        client = HolochainClient(admin_url=f"ws://127.0.0.1:{admin}", app_url=f"ws://127.0.0.1:{app}",
                                 token_file=home / "holochain/app.token", checkpoint_sync=True)
        stack.callback(client.close)
        if not shared:
            create_identity(identity)
            register_peer_identity(identity_path=identity, holochain=client)
            service = Worker(home / "shards", BUDGET, allow_training=True)
        else:
            from velveteen.parallel_pool import Pool
            if peer_registration_status(identity_path=identity, holochain=client)["status"] != "connected":
                register_peer_identity(identity_path=identity, holochain=client)
            worker = Worker(home / "shared-v2/shards", POOL_BUDGET, allow_training=True)
            service = Pool(home, identity, worker, home / "run", home / "holdout")
        wire = MeasuredWire(client, identity, service.handle)
        wire.calls, wire.failed = Counter(), set()
        stack.callback(wire.close)
        if shared:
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


def desktop_fixture(home):
    from velveteen.dataset import load_prepared_dataset, prepare_dataset

    reference(home, compare_step=False)
    samples = {
        "lesson": ("The birds return to the port. A ship sails towards the harbour.",
                   "The gulls return to the port. A ship sails into the harbour. A sailor watches the tide."),
        "holdout": ("The gulls return to the harbour. A ship sails into the port.",
                    "A ship sails to the port. The gulls return as the tide turns."),
    }
    for name, paragraphs in samples.items():
        raw = home / f"{name}.txt"
        raw.write_text("\n\n".join(paragraphs))
        prepare_dataset(raw, home / name, f"Synthetic harbour {name}", "CC0-1.0")
    evaluation = load_prepared_dataset(home / "holdout")
    for folder in ("dataset", "lesson"):
        data = load_prepared_dataset(home / folder)
        assert data.manifest["dataset_id"] != evaluation.manifest["dataset_id"]
        assert set(data.train_documents).isdisjoint(evaluation.validation_documents)


def settled(pool, wire, generation, peers, *, child=None, timeout=420):
    """Drive the same membership and model checks independently on each desktop."""
    deadline = time.monotonic() + timeout
    report_at = 0
    while time.monotonic() < deadline:
        if child is not None and child.poll() is not None:
            raise RuntimeError("other desktop stopped before synchronization")
        profiles = wire.refresh()
        pool.refresh(profiles)
        status = pool.status()
        model = status["model"]
        if time.monotonic() >= report_at:
            print(json.dumps(dict(waiting_for_generation=generation, expected_peers=peers, peers=status["peers"],
                                  signed_profiles=len(profiles), failed_contacts=len(wire.failed),
                                  synced=status["synced"], backed_up=status["backed_up"],
                                  generation=model["generation"], network_generation=status["network_generation"],
                                  layers=model["layers"],
                                  assigned=len(model["assigned_bytes"]), warning=bool(status["warning"]))),
                  file=sys.stderr, flush=True)
            report_at = time.monotonic() + 30
        if (status["peers"] == peers and status["synced"] and (peers == 1 or status["backed_up"])
                and model["generation"] == generation and model["layers"] == BLOCKS + 1
                and len(model["assigned_bytes"]) == peers):
            assert all(0 < size <= POOL_BUDGET for size in model["assigned_bytes"].values())
            assert status["agent"] == wire.agent_id
            assert status["network_generation"] == generation
            return model
        time.sleep(2)
    raise TimeoutError(f"desktop did not synchronize generation {generation} across {peers} computers")


def verify_learning(pool, model, author):
    """Replay the local signed chain, including the other participant's original signature."""
    journal, tip = pool.pipe.journal, pool.pipe.tip
    revision = journal.verify(tip)
    assert revision["author"] == author and revision["action"] == "train"
    assert revision["model_id"] == model["model_id"] and revision["generation"] == model["generation"]
    parent = journal.read(revision["previous"])
    assert parent["generation"] + 1 == revision["generation"] and parent["model_id"] != revision["model_id"]
    assert parent["config"]["n_layers"] == revision["config"]["n_layers"] == BLOCKS + 1
    assert revision["evidence"]["after"] < revision["evidence"]["before"]
    return tip, revision


def train_once(home, pool, generation):
    result = pool.train_once(home / "lesson", lr=LR, start=0)
    assert result["generation"] == generation and result["accepted"]
    assert math.isfinite(result["after"]) and result["before"] - result["after"] >= 1e-6
    assert pool.status()["network_generation"] == generation
    return result


def chat(pool):
    reply = pool.post("/api/chat", {"prompt": "A ship sails into the harbour", "max_new_tokens": 3})
    assert reply["text"] and reply["revision"] == pool.pipe.tip
    assert reply["generation"] == pool.status()["model"]["generation"]
    return reply["text"]


def first_desktop(home, admin, app):
    # Both desktops use the same Pool. Only the local button presses differ.
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with participant(home, admin, app, shared=True) as (pool, wire):
        generation = pool.status()["model"]["generation"]
        if generation == 0:
            initial = settled(pool, wire, 0, 2)
            # A deliberately sub-precision learning rate exercises a real
            # rejected distributed step without changing the model or history.
            peer, = set(initial["assigned_bytes"]) - {wire.agent_id}
            local = pool.worker.used
            available = pool.call(peer, "capacity", {})[0]["disk_free"]
            # The candidate can be byte-identical to the previous model. Check
            # scratch usage during evaluation as well as after cleanup, so
            # content-addressed deduplication alone cannot pass this drill.
            evaluate = pool.pipe._evaluate
            peaks = []

            def measure_trial(state, windows):
                if "_trial" in state:
                    peaks.append((pool.worker.used - local,
                                  available - pool.call(peer, "capacity", {})[0]["disk_free"]))
                return evaluate(state, windows)

            pool.pipe._evaluate = measure_trial
            try:
                rejected = pool.train_once(home / "lesson", lr=1e-80, start=0)
            finally:
                del pool.pipe._evaluate
            assert len(peaks) == 1 and min(peaks[0]) > 0
            assert not rejected["accepted"] and rejected["generation"] == 0
            assert pool.worker.used == local and not pool.worker.trials
            assert pool.call(peer, "capacity", {})[0]["disk_free"] == available
            assert pool.status()["model"]["revision"] == initial["revision"]
            assert pool.worker.reclaimed_shards > 0
            print("Rejected trial released temporary weights on both peers", file=sys.stderr, flush=True)
            wire.calls.clear()
            train_once(home, pool, 1)
            assert pool.status()["model"]["model_id"] != initial["model_id"]
            assert {"shared/forward", "shared/backward", "shared/promote"} <= {op for _, op in wire.calls}
        else:
            assert generation == 1, "the first desktop did not reopen its previous learning"
            assert pool.status()["network_generation"] == 1
            first_tip, _ = verify_learning(pool, pool.status()["model"], wire.agent_id)
            current = settled(pool, wire, 2, 2)
            other, = set(current["assigned_bytes"]) - {wire.agent_id}
            _, revision = verify_learning(pool, current, other)
            assert revision["previous"] == first_tip
            chat(pool)
        while not stop.wait(2):
            pool.refresh(wire.refresh())


def late_desktop(home, admin, app):
    """Observe the public status during a normal sync, before switching the chat model."""
    with participant(home, admin, app, shared=True) as (pool, wire):
        initial = pool.status()
        assert initial["network_generation"] == initial["model"]["generation"] == 0
        assert initial["job"] == {"status": "idle"}
        observations = set()
        adopt = pool.pipe.adopt

        def observe(tip, body):
            status = pool.status()
            observations.add((status["network_generation"], status["model"]["generation"]))
            return adopt(tip, body)

        pool.pipe.adopt = observe
        current = settled(pool, wire, 2, 2)
        assert (2, 0) in observations, "the counter did not advance before local model adoption"
        other, = set(current["assigned_bytes"]) - {wire.agent_id}
        assert wire.calls[other, "shared/record"] >= 1
        assert wire.calls[other, "history-records"] >= 2
        _, revision = verify_learning(pool, current, other)
        assert pool.pipe.journal.read(revision["previous"])["generation"] == 1
        assert pool.status()["job"] == {"status": "idle"} and pool.status()["readers"] == 0
        assert pool.training_thread is None


def book_peer(home, admin, app):
    """Reopen the fully synchronized late arrival as an idle layer host."""
    stop = Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    with participant(home, admin, app, shared=True) as (pool, wire):
        assert pool.status()["model"]["generation"] == 2
        while not stop.wait(1):
            pool.refresh(wire.refresh())
        assert pool.status()["job"] == {"status": "idle"}
        peer, = set(pool.model["assigned_bytes"]) - {wire.agent_id}
        _, revision = verify_learning(pool, pool.model, peer)
        assert revision["evidence"]["provenance"]["reader"] == "pg-book-123"


def distributed_book(home, pool, wire, child):
    """Keep the mirror synthetic. Use real gradients, transfers, score checks and storage."""
    import gzip
    from unittest.mock import patch
    from velveteen import language_data as source
    from velveteen.dataset import load_prepared_dataset
    from velveteen.parallel_learning import train

    raw = (b"The birds return to the port. A ship sails towards the harbour.\n\n"
           + b"A ship sails into the harbour. The gulls return to the port. " * 5
           + b"A sailor watches the tide.")
    folder = home / "synthetic-book"
    source._prepare_book(raw.decode(), folder, dict(
        source_id="pg-book-123", source="Synthetic harbour book", author="Synthetic author",
        language="en", source_url=source.discovery_url(123), license=source.DISCOVERY_LICENSE,
        raw_bytes=len(raw), raw_sha256=sha256(raw).hexdigest()))
    book = load_prepared_dataset(folder)
    catalog = gzip.compress(b"Text#,Type,Issued,Title,Language,Authors,Subjects,LoCC,Bookshelves\n"
                            b"123,Text,2001-01-01,Synthetic harbour book,en,Author 1800-1880,Fiction,PR,\n")
    total = len(pool.pipe.tokenizer.encode_documents(book.train_documents)) - 1
    width = pool.pipe.config.context_length
    assert total > 2 * width and total % width
    initial = settled(pool, wire, 2, 2, child=child)
    peer, = set(initial["assigned_bytes"]) - {wire.agent_id}
    wire.calls.clear()
    results = []

    def report(event):
        assert event["status"] != "retrying", "expected a single complete synthetic book"
        if event["status"] == "completed":
            results.append(event)
            pool._snapshot()

    with patch.object(source, "download_book_index", return_value=catalog), \
            patch.object(source, "acquire_discovered", return_value=book) as fetch, \
            patch.object(source, "check_book_online", return_value=False), \
            patch.object(source, "_mirror_bytes", side_effect=AssertionError("unexpected external request")):
        # Reopen the reader partway through the same edition to verify durable progress.
        for steps in (2, math.ceil(total / width) - 2):
            train(pool.pipe, pool.identity, pool.evaluation, discover_books=True, steps=steps,
                  cancel=Event(), report=report)
        assert fetch.call_count == 1
    assert [r["provenance"]["start"] for r in results] == [
        min(offset, total - width) for offset in range(0, total, width)]
    assert [r["reading"]["position"] for r in results] == [
        min(offset + width, total) for offset in range(0, total, width)]
    assert len({r["lr"] for r in results}) > 1
    assert all(r["lr"] == prev["reading"]["lr"] for prev, r in zip(results, results[1:]))
    accepted = sum(r["accepted"] for r in results)
    assert 0 < accepted < len(results) and not pool.worker.trials
    assert all(wire.calls[peer, op] for op in ("shared/forward", "shared/backward", "shared/promote"))
    final = settled(pool, wire, 2 + accepted, 2, child=child)
    _, revision = verify_learning(pool, final, wire.agent_id)
    assert revision["evidence"]["provenance"]["book"]["dataset_id"] == book.manifest["dataset_id"]
    print(json.dumps(dict(book_targets=total, windows=len(results), accepted=accepted,
                          rates=[r["lr"] for r in results], generation=final["generation"])), flush=True)


def shared_desktops(root, uri):
    """Train together, recover the learned decoder alone and reconnect the original identity."""
    seed = "private-shared-decoder-" + secrets.token_hex(24)
    first = root / "first"
    with ExitStack() as original, ExitStack() as survivor:
        installation = original.enter_context(shared_installation(first, seed, uri))
        child = original.enter_context(worker_process(installation, "_desktop"))
        print("Started the independent shared-learning drill on a new private DNA.", flush=True)
        node, admin, app = survivor.enter_context(shared_installation(root / "second", seed, uri))
        pool, wire = survivor.enter_context(participant(node.data, admin, app, shared=True))
        starter = pool.status()["model"]
        assert starter["generation"] == 0 and starter["layers"] == BLOCKS
        shared = settled(pool, wire, 1, 2, child=child)
        other, = set(shared["assigned_bytes"]) - {wire.agent_id}
        assert shared["model_id"] != starter["model_id"]
        first_tip, first_revision = verify_learning(pool, shared, other)
        print(json.dumps(dict(generation=1, loss_before=first_revision["evidence"]["before"],
                              loss_after=first_revision["loss"], model_bytes=shared["weight_bytes"],
                              assigned_bytes=sorted(shared["assigned_bytes"].values()))), flush=True)
        together = chat(pool)
        original.close()
        assert child.returncode == 0, "the first desktop failed its training checks"
        print("First desktop and conductor offline. Recovering generation 1 locally.", flush=True)
        solo = settled(pool, wire, 1, 1, timeout=180)
        assert solo["model_id"] == shared["model_id"] and pool.pipe.tip == first_tip and chat(pool) == together
        wire.calls.clear()
        result = train_once(node.data, pool, 2)
        assert not any(op in ("shared/forward", "shared/backward") for _, op in wire.calls)
        learned = pool.status()["model"]
        assert learned["generation"] == 2 and learned["model_id"] != solo["model_id"]
        second_tip, revision = verify_learning(pool, learned, wire.agent_id)
        assert revision["previous"] == first_tip
        continuation = chat(pool)
        print(json.dumps(dict(generation=2, loss_before=result["before"], loss_after=result["after"],
                              recovered_layers=learned["layers"])), flush=True)
        with shared_installation(first, seed, uri, reopen=True) as installation, \
                worker_process(installation, "_desktop") as child:
            final = settled(pool, wire, 2, 2, child=child)
            assert final["model_id"] == learned["model_id"] and other in final["assigned_bytes"]
            assert pool.pipe.tip == second_tip and chat(pool) == continuation
        assert child.returncode == 0, "the returning desktop failed its recovery checks"
        # Retire the returning desktop before introducing a fresh identity, so
        # this is a late join with two online computers, not a third growth step.
        settled(pool, wire, 2, 1, timeout=180)
        assert pool.pipe.tip == second_tip
        with shared_installation(root / "newcomer", seed, uri) as installation, \
                worker_process(installation, "_newcomer") as child:
            deadline = time.monotonic() + 480
            report_at = 0
            while child.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("the new desktop did not finish its generation checks")
                profiles = wire.refresh()
                pool.refresh(profiles)
                if time.monotonic() >= report_at:
                    print(json.dumps(dict(survivor_peers=pool.status()["peers"], signed_profiles=len(profiles),
                                          failed_contacts=len(wire.failed))), file=sys.stderr, flush=True)
                    report_at = time.monotonic() + 30
                time.sleep(2)
            assert child.returncode == 0, "the new desktop failed its generation checks"
            assert pool.pipe.tip == second_tip
            with worker_process(installation, "_book_peer") as host:
                distributed_book(node.data, pool, wire, host)
            assert host.returncode == 0, "the book worker did not independently verify the new revision"
    print("A fresh idle desktop saw network generation 2 at local generation 0 and caught up. "
          "All private desktop conductors stopped.", flush=True)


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
    print("All three layer-placement conductors stopped.", flush=True)
    shared_desktops(root, uri)


def packaged_subjects(home):
    """Run the installed reader on disposable weights, without a mirror or real workspace."""
    from unittest.mock import patch
    from velveteen import layer_trial, learning_health
    from velveteen.book_queue import BookQueue
    from velveteen.identity import create_identity
    from velveteen.parallel_learning import train
    from velveteen.parallel_pool import Pool
    from velveteen.parallel_worker import Worker
    from velveteen.study_guard import StudyGuard
    from velveteen.study_material import SUBJECTS

    home.mkdir()
    desktop_fixture(home)
    identity = home / "reader.key"
    create_identity(identity)
    # Subject attempts can all be rejected. Use two known improving lessons
    # in a separate store to exercise actual retirement across a restart.
    solo = home / "solo"
    for generation in (1, 2):
        worker = Worker(solo / "shared-v2/shards", POOL_BUDGET, allow_training=True)
        pool = Pool(solo, identity, worker, home / "run", home / "holdout")
        try:
            if generation == 2:
                assert pool.pipe.tip == parent
            train_once(home, pool, generation)
            assert not (pool.root / "retention.json").exists()
            keep = pool.pipe._seed_digests | set(pool.pipe.state["digests"])
            stored = {"sha256:" + p.stem for p in worker.root.glob("*/*.safetensors")}
            assert stored == keep
            if generation == 1:
                parent = pool.pipe.tip
                assert worker.reclaimed_history_bytes == 0
            else:
                assert pool.pipe.journal.verify(parent)["generation"] == 1
                assert worker.reclaimed_history_bytes > 0 and worker.reclaimed_history_shards > 0
                print("Verified automatic cleanup after restart, freed", worker.reclaimed_history_bytes, "bytes", flush=True)
        finally:
            pool.close()

    # Rehearse an upgrade with two complete generations and no solo
    # receipts. Check the original limits and a late peer reference after
    # reopening with only the selected stages on disk.
    previous = home / "previous"
    for restart in (False, True):
        worker = Worker(previous / "shared-v2/shards", POOL_BUDGET, allow_training=True)
        pool = Pool(previous, identity, worker, home / "run", home / "holdout")
        try:
            pipe = pool.pipe
            if not restart:
                with patch.object(pipe, "_compact", return_value=None):
                    train_once(home, pool, 1)
                    anchor = pipe.tip
                    scores = StudyGuard.for_measurement(pipe).measure(pipe, pipe.state)
                    train_once(home, pool, 2)
                tip = pipe.tip
                reply = chat(pool)
                pipe.study_guard = StudyGuard.open(pipe, pipe.journal.evaluation, enable=True)
                limits = pipe.study_guard.limits
                for _ in range(100):
                    pool.cleanup.advance(pool)
                    if not pool.cleanup.walk:
                        break
                assert pool.cleanup.freed > 0 and not pool.cleanup.deferred
            assert pipe.tip == tip and chat(pool) == reply
            assert pipe.study_guard.limits == limits and len(limits) == 7
            assert pipe.study_guard.accepts(pipe, pipe.state)
            assert pipe.journal.verify(anchor)["generation"] == 1
            assert pipe.study_records.read(pipe, anchor) == scores
            assert {"sha256:" + p.stem for p in worker.root.glob("*/*.safetensors")} == set(pipe.state["digests"])
            assert not list(worker.root.glob("*/*.vd1"))
        finally:
            pool.close()
    print("Verified current-only migration, signed measurements and seven original limits across restart.", flush=True)

    results = []

    def report(event):
        if event["status"] == "completed":
            results.append(event["study"]["subject"])

    for restart in (False, True):
        worker = Worker(home / "shared-v2/shards", 16 * 1024**2, allow_training=True)
        pool = Pool(home, identity, worker, home / "run", home / "holdout")
        try:
            pipe = pool.pipe
            if restart:
                assert pipe.tip == tip and pipe.study_guard.limits == limits
                assert pipe.health.snapshot["reading"] == reading
            else:
                assert pipe.study_guard is None
            with patch.object(BookQueue, "acquire", return_value=(None, 60)):
                train(pipe, identity, pool.evaluation, discover_books=True, mixed_curriculum=True,
                      steps=3, cancel=Event(), report=report)
            tip, limits = pipe.tip, pipe.study_guard.limits
            assert set(limits) == {"literature", *SUBJECTS}
            assert pipe.study_guard.accepts(pipe, pipe.state) and not worker.trials
            reading = pipe.health.snapshot["reading"]
            assert reading["fresh"] == len(reading["sources"]) == len(results)
            assert reading["modes"]["fresh"]["attempts"] == len(results)
            if restart:
                # Simulate the scheduling thresholds only. Use real installed
                # weights, lessons, comparison arms and evaluation checks.
                observer = pipe.health
                observer.reading.state["level"] = 2
                with patch.object(BookQueue, "acquire", return_value=(None, 60)):
                    def step():
                        train(pipe, identity, pool.evaluation, discover_books=True, mixed_curriculum=True,
                              steps=1, cancel=Event(), report=lambda _: None)
                    step()
                    assert observer.snapshot["reading"]["last"]["context"] == 2 * pipe.config.context_length
                    observer.active = learning_health.Period()
                    observer.completed = [learning_health.Period(learning_health.WINDOW, seconds=1.)] * learning_health.PATIENCE
                    assert observer.due(pipe)
                    step()
                trial = observer.snapshot["trial"]
                assert trial["attempts"] == layer_trial.STEPS
                assert observer.active.attempts == 1 and not worker.trials
                assert pipe.study_guard.accepts(pipe, pipe.state)
                print("Verified Learning Health across restart, extended context and a simulated plateau",
                      "with a measured layer comparison:", trial["status"], flush=True)
        finally:
            pool.close()
    assert len(SUBJECTS) == 6 and tuple(results) == SUBJECTS
    print("Verified six packaged subjects, seven retention checks and automatic solo cleanup across restart.", flush=True)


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
        packaged_subjects(root / "mixed-reader")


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
    elif sys.argv[1:] == ["_desktop_fixture"]:
        desktop_fixture(Path.cwd())
    elif len(sys.argv) == 4 and sys.argv[1] == "_desktop":
        first_desktop(Path.cwd(), int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "_newcomer":
        late_desktop(Path.cwd(), int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "_book_peer":
        book_peer(Path.cwd(), int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "_worker":
        serve(Path.cwd(), int(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
