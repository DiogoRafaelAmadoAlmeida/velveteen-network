"""Private Holochain lab. Finite open measurements are local. External open trials require manual consent."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import torch

from run_native_peer_exchange import (REPO_ROOT, LEARNING_HAPP, LEARNING_HAPP_SHA256, sandbox_command,
    start_sandbox_process, stop_sandbox_conductor, wait_for_port)
from velveteen import enrollment as en, coordination as hc
from velveteen.catalog import SPLITS
from velveteen.checkpoint import save_checkpoint
from velveteen.config import ModelConfig
from velveteen.dataset import load_prepared_dataset
from velveteen.education import policy_for
from velveteen.generations import ActiveModelRegistry
from velveteen.holochain_bridge import HolochainClient, issue_app_token, read_index
from velveteen.identity import create_identity
from velveteen.model import VelveteenLM
from velveteen.parallel_network import delegate, wait_for
from velveteen.peer_transport import _peer_profile, _verified_profile_record
from velveteen.synchronization import RoundPolicy, SyncPolicy
from velveteen.tokenizer import ByteBPETokenizer

sys.path.insert(0, str(REPO_ROOT/"scripts"/"language"))
from education_material import prepare


def bridge(path, port, *, sharded=False):
    return HolochainClient(admin_url=f"ws://127.0.0.1:{port}", app_url=f"ws://127.0.0.1:{port+1}",
                          token_file=path/"app.token", checkpoint_sync=True, discovery_session=sharded)


def register_fresh_cell(client, key, agent, *, sharded=False):
    """Only for a just-created cell and key. Never enumerate the network to register it."""
    author = wait_for("new cell identity", client.local_agent_pubkey, 90)
    profile = _peer_profile(identity_path=key, holochain_agent_pubkey=author)
    if profile["agent_id"] != agent:
        raise ValueError("unexpected registration key")

    def lookup():
        rows = read_index(client, "profiles-by-id", agent_ids=[agent])
        if not isinstance(rows, list) or len(rows) > 1024:
            raise ValueError("invalid or saturated identity binding")
        for row in rows:
            if (not isinstance(row, dict) or not _verified_profile_record(row)
                    or row.get("profile") != profile):
                raise ValueError("unexpected or conflicting identity binding")
        return rows

    # A fresh cell joining a busy network can outlive a bridge session
    # during its first read. Retry only reads before and after the one write.
    if wait_for("initial identity lookup", lookup, 180 if sharded else 90):
        raise ValueError("expected an unregistered identity")
    try:
        if sharded:
            client.call("keyed-profile-v1", profile=profile)
        else:
            client.publish_peer_profile(profile)
    except (RuntimeError, TimeoutError) as error:
        if not any(term in str(error).lower() for term in ("timeout", "timed out", "unresponsive")):
            raise
        # A local zome write may have succeeded despite a lost answer. Never repeat it.
    wait_for("exact signed identity confirmation", lambda: lookup() or None, 120)


def fixtures(root, alice, readers):
    for k in SPLITS:
        if load_prepared_dataset(alice if k == "pg-alice-11" else readers/k).manifest["dataset_id"] != SPLITS[k]:
            raise ValueError("use only the three pinned offline training splits")
    seed = root/"seed"
    torch.set_num_threads(1)
    torch.manual_seed(93)
    tokenizer = ByteBPETokenizer.train(["Harbour tales"], vocab_size=280, chat_format=True)
    tokenizer.save(seed/"tokenizer.json")
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=128, d_model=32, n_layers=1, n_heads=2)
    model = VelveteenLM(config)
    fixture = en.digest("disposable random initialization")
    save_checkpoint(seed, model, torch.optim.AdamW(model.parameters()), torch.Generator(), 0, config, {},
                    tokenizer.tokenizer_id, fixture, fixture, {}, [])
    return seed, prepare(root/"evaluation")


def participant(config):
    if config.pop("sharded", False):
        from open_actor import actor
    else:
        from parallel_actor import actor
    actor(**config)


def standalone(arguments):
    from join_parallel import main
    main(arguments)


def infrastructure(bootstrap, native_bootstrap, native_relay, seed, late_mode, rounds, *, sharded=False):
    """Only hc sandbox receives remote infrastructure URLs. No participant connects directly."""
    if sharded and late_mode != "embedded" and (late_mode != "external" or rounds != 0):
        raise ValueError("external open trials require manual dashboard consent and --rounds 0")
    if not sharded and (late_mode not in ("embedded", "standalone", "external")
                        or late_mode != "embedded" and rounds != 3):
        raise ValueError("the late participant requires a three-round experiment")
    if late_mode == "external":
        if (bootstrap is not None or not seed or not seed.startswith("parallel-") or len(seed) != 41
                or set(seed[9:]) - set("0123456789abcdef")):
            raise ValueError("preconfigure an isolated parallel- network with 32 random hexadecimal digits")
        for value in (native_bootstrap, native_relay):
            u = urlsplit(value or "")
            if (u.scheme != "https" or not u.hostname or u.username is not None or u.password is not None
                    or u.query or u.fragment or any(c.isspace() for c in value) or not u.path.endswith("/")
                    or u.hostname.rstrip(".") in {"dev-test-bootstrap2.holochain.org", "use1-1.relay.n0.iroh-canary.iroh.link"}):
                raise ValueError("supply authorized private Holochain bootstrap and relay base URLs")
        return native_bootstrap, native_relay, seed
    if (native_bootstrap or native_relay or seed or type(bootstrap) is not int or not 1024 <= bootstrap <= 65535):
        raise ValueError("local rehearsals require a private loopback Kitsune port")
    uri = f"http://127.0.0.1:{bootstrap}/"
    return uri, uri, "parallel-" + secrets.token_hex(16)


def observe_open_first(observer, pin):
    """Provision new cells only after a founder independently verifies the certified successor."""
    from velveteen.open_registry import OpenRegistry
    from velveteen.open_training import OpenChannel
    from velveteen.parallel_network import discover

    with ExitStack() as stack:
        client = bridge(observer.path, observer.port, sharded=True)
        stack.callback(client.close)
        registry = wait_for("open governance", lambda: discover(
            client, pin, observer.path / "observer.json", registry_type=OpenRegistry), 900)
        channel = OpenChannel(client, observer.key, registry, timeout=1200)
        stack.callback(channel.transfer.close)
        channel.transfer.start(client)
        record, _ = channel.finalized(registry.network.seed)
        _, tip = registry.replay([record])
        if tip["generation"] != 1:
            raise ValueError("expected the first certified generation before growth")


def run(root, alice, readers, port, bootstrap, workers, rounds, *, interactive=False, late_mode="embedded",
        native_bootstrap=None, native_relay=None, network_seed=None, open_bundle=None, open_joiners=0):
    if (type(open_joiners) is not int or open_joiners < 0
            or open_joiners and (open_bundle is None or rounds < 2)):
        raise ValueError("--open-joiners requires a nonnegative count, --open-bundle and at least two finite rounds")
    sharded = open_bundle is not None
    uri, relay, net = infrastructure(bootstrap, native_bootstrap, native_relay, network_seed, late_mode, rounds,
                                     sharded=sharded)
    bundle = open_bundle if sharded else LEARNING_HAPP
    port_count = 2 * (workers + open_joiners + 7)
    if sharded and (rounds < 0 or workers < 2 or port+port_count > 65535
                    or sha256(bundle.read_bytes()).hexdigest() !=
                    "7e7da381c8f1531a8a5d3b552bc1cc23472b61c97211a81595199f6dc377264e"):
        raise ValueError("use a verified sharded bundle and private lab ports")
    if (not root.is_relative_to((REPO_ROOT/"work").resolve())
            or sha256(LEARNING_HAPP.read_bytes()).hexdigest() != LEARNING_HAPP_SHA256
            or not sharded and not 3 <= workers <= 16 - int(rounds >= 3)
            or not 1024 <= port <= 65000 or port <= 8889 and port+port_count > 8888
            or bootstrap is not None and port <= bootstrap < port + max(port_count, 64)):
        raise ValueError("use an isolated work directory, verified hApp and unused ports")
    for offset in range(port_count):
        with socket.socket() as test:
            test.bind(("127.0.0.1", port+offset))
    if bootstrap is not None:
        with socket.create_connection(("127.0.0.1", bootstrap), timeout=2):
            pass
    root.mkdir(exist_ok=False, parents=True, mode=0o700)
    seed, evaluation = fixtures(root, alice, readers)
    started, nodes, actors = time.monotonic(), [], []
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    def event(*message):
        print(f"+{time.monotonic()-started:.1f}", *message, flush=True)

    def start(index, register=True):
        name = f"original-{index}" if index < 2 else f"review-{index-2}" if index < 6 else f"trainer-{index-6}"
        path = root/name
        (path/"conductors").mkdir(parents=True)
        p = port + 2*index
        cmd = sandbox_command(path, network_seed=net, admin=p, app=p+1)
        # Iroh appends its own relay path to the configured base URL.
        cmd[cmd.index(str(LEARNING_HAPP)):] = [str(bundle), "network", "--bootstrap", uri, "quic", relay]
        with (path/"conductor.log").open("x") as log:
            proc = start_sandbox_process(cmd, path, log)
        key = path/"agent"
        node = SimpleNamespace(name=name, path=path, port=p, key=key, proc=proc)
        nodes.append(node)
        # hc sandbox --run opens the app interface after the admin interface.
        # Wait for both before the bridge can attempt to attach that same port.
        wait_for_port(proc, p, timeout=300)
        wait_for_port(proc, p+1, timeout=300)
        issue_app_token(admin_url=f"ws://127.0.0.1:{p}", app_id="velveteen_network",
                        app_port=p+1, output_path=path/"app.token")
        if not register:
            return node
        node.client = bridge(path, p, sharded=sharded)
        node.agent = create_identity(key)["agent_id"]
        try:
            register_fresh_cell(node.client, key, node.agent, sharded=sharded)
        finally:
            node.client.close()
        event(name, "registered")
        return node

    try:
        # Only bootstrap settings, random initialization and the two public holdouts
        # are common inputs. No participant can read another's learned artifacts.
        startup_parallelism = 1 if sys.platform == "darwin" else 2
        with ThreadPoolExecutor(max_workers=startup_parallelism) as pool:
            founders = list(pool.map(start, range(6)))
        originals, reviewers = founders[:2], founders[2:]
        members = {n.agent for n in originals}
        ids = [load_prepared_dataset(p).manifest["dataset_id"] for p in evaluation]
        state = ActiveModelRegistry(root/"genesis.json").initialize(seed, members, ids,
                round_policy=RoundPolicy(), education_policy=policy_for(members))
        network = SyncPolicy.from_registry(state)
        pin = en.digest(network.export())
        # The operator keeps its own pre-delegation trust anchor for offline replay.
        # No actor receives a file or reads another participant's observations.
        (root/"original-policy.sha256").write_text(pin+"\n", encoding="ascii")
        if late_mode == "external" or sharded and rounds == 0:
            event("original installation trust pin", pin)
            if sharded:
                event("private Holochain network seed", net)
        for n in originals:
            proposal = (en.proposal(network, network.seed, [r.agent for r in reviewers], rate_seconds=60, replicas=4)
                        if sharded else en.proposal(network, network.seed, [reviewers[0].agent], rate_seconds=3600))
            hc.endorse(n.client, network, network.seed, proposal, n.key)
        for n in originals:
            upgraded = wait_for("membership policy", lambda: hc.discover(n.client, pin))
            from velveteen.parallel_reduction import OPEN_RULES, RULES
            delegate(n.client, upgraded, [r.agent for r in reviewers], n.key, rules=OPEN_RULES if sharded else RULES)
            n.client.close()
        event("both original authorities delegated through Holochain")
        with ThreadPoolExecutor(max_workers=startup_parallelism) as pool:
            cohort = list(pool.map(start, range(6, 6+workers)))
        event("initial population", len(nodes))
        if interactive:
            input("Press Return to start the isolated actors. ")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        # Spawn independent processes from a clean, preloaded Python interpreter.
        # The parent observes exit status and collects results after the run only.
        mp.set_forkserver_preload(["parallel_preload"])
        ctx = mp.get_context("forkserver")
        def launch(n, role, late=0):
            config = dict(path=n.path, port=n.port, role=role, pin=pin, seed=seed if not late else None,
                          evaluation=evaluation, alice=alice, readers=readers, workers=workers,
                          rounds=rounds, late=late, sharded=sharded)
            if sharded:
                config["open_joiners"] = open_joiners
            proc = ctx.Process(target=participant, args=(config,), name=n.name)
            proc.start()
            actors.append(proc)
        for n in reviewers:
            launch(n, "review")
        for n in cohort:
            launch(n, "train")
        auditor = min(originals, key=lambda x: x.agent)
        if not sharded:
            launch(auditor, "audit")
        if open_joiners:
            observe_open_first(auditor, pin)
            event("V1 certificate independently replayed, provisioning empty trainers", open_joiners)
            # Stagger expensive sandbox creation on this one host. Already
            # running learners keep enrolling and training independently.
            for index in range(6+workers, 6+workers+open_joiners):
                launch(start(index), "train", late=1)
        if rounds >= 3 and not sharded:
            from velveteen.parallel_network import discover, Channel
            observer = max(originals, key=lambda x: x.agent)
            registry = wait_for("governance", lambda: discover(observer.client, pin, observer.path/"observer.json"))
            channel = Channel(observer.client, observer.key, registry, timeout=1000)
            first, _ = channel.finalized(network.seed)
            event("V1 certificate independently observed")
            # Start a new sandbox while V2 is open. It will request its first
            # checkpoint only after V2 and never receives the fixture path.
            if late_mode == "embedded":
                newcomer = start(6+workers)
                launch(newcomer, "train", late=2)
            elif late_mode == "standalone":
                newcomer = start(6+workers, register=False)
                # Only pre-provisioned public sources, trust root, local cell
                # credentials and settings. The joining CLI discovers V2 itself.
                newcomer.measurement = root/"late-device"/"measurement.json"
                arguments = ["--root", str(newcomer.measurement.parent), "--admin-port", str(newcomer.port),
                             "--app-port", str(newcomer.port+1), "--token", str(newcomer.path/"app.token"),
                             "--pin", pin, "--alice", str(alice), "--readers", str(readers), "--dashboard-port", "0",
                             "--rehearsal", "disposable-late", "--test-consent", "YES"]
                proc = ctx.Process(target=standalone, args=(arguments,), name=newcomer.name)
                proc.start()
                actors.append(proc)
            else:
                event("waiting for the authorized external training offer over Holochain")
            observer.client.close()
        deadline = time.monotonic()+1200*rounds
        while any(p.is_alive() for p in actors):
            failed = [p.name for p in actors if p.exitcode not in (0, None)]
            if failed or rounds and time.monotonic() > deadline:
                raise RuntimeError(f"actor failure or timeout: {failed}")
            time.sleep(2)
        assert all(p.exitcode == 0 for p in actors)
        if not rounds:
            # Continuous operation has no expected participant set, finite
            # completion report, or cross-host timing assertions.
            return
        results = {}
        for n in nodes:
            measurement = getattr(n, "measurement", n.path/"measurement.json")
            if measurement.exists():
                results[n.name] = json.loads(measurement.read_text())
        assert len(results) == len(actors)
        report = {"environment": sys.platform, "setup_head": commit, "commit": revision, "seconds": time.monotonic()-started,
                  "conductors": len(nodes), "training_population": workers + open_joiners, "actors": results,
                  "delegation": json.loads(((reviewers[0] if sharded else auditor).path/"public.json").read_text())}
        if sharded:
            from open_actor import verify_trial
            report["open_joiners"] = open_joiners
            report["observed"] = verify_trial(results, workers, rounds, open_joiners)
            event("prefix training", report["observed"])
        assert all(n.proc.poll() is None for n in nodes)
        if late_mode == "external":
            # Never collect the other computer's files or interpret its clock as ours.
            rows = results[auditor.name]["rounds"]
            outsiders = rows[-1]["offers"].keys() - {n.agent for n in cohort}
            if len(outsiders) != 1 or any(outsiders & r["grants"].keys() for r in rows[:-1]):
                raise RuntimeError("no unique new participant in the approved successor")
            report["scope"] = "host observations only, no external process or timing assertions"
            (root/"host-observations.json").write_text(json.dumps(report, indent=2)+"\n")
            event("host verified the external contribution through Holochain")
        else:
            (root/"result.json").write_text(json.dumps(report, indent=2)+"\n")
            event("all participants verified", rounds, "generations")
    except Exception:
        if interactive:
            import traceback
            traceback.print_exc()
            input("Trial paused for diagnosis. Press Return to shut down the isolated conductors. ")
        raise
    finally:
        for actor in actors:
            if actor.is_alive():
                actor.terminate()
            actor.join(5)
        for n in nodes:
            if hasattr(n, "client"):
                n.client.close()
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda n: stop_sandbox_conductor(n.proc, n.path), nodes))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for flag in ("root", "alice", "readers"):
        cli.add_argument("--"+flag, type=lambda s: Path(s).resolve(), required=True)
    cli.add_argument("--port", type=int, default=36600)
    cli.add_argument("--bootstrap", type=int, help="local Kitsune port, omitted only for external mode")
    cli.add_argument("--late-mode", choices=("embedded", "standalone", "external"), default="embedded")
    cli.add_argument("--native-bootstrap", help="authorized private native Holochain bootstrap base URL")
    cli.add_argument("--native-relay", help="authorized private native Holochain relay base URL")
    cli.add_argument("--network-seed", help="fresh preconfigured external rehearsal seed")
    cli.add_argument("--open-bundle", type=lambda s: Path(s).resolve(), help="opt into the isolated prefix rules")
    cli.add_argument("--open-joiners", type=int, default=0, metavar="COUNT",
                     help="provision empty trainers after V1 in a finite multi-round open rehearsal")
    cli.add_argument("--workers", type=int, default=9)
    cli.add_argument("--rounds", type=int, default=1, help="0 opens persistent, manually enabled dashboards with --open-bundle")
    cli.add_argument("--interactive", action="store_true", help="hold isolated cells for a local operator before starting")
    args = cli.parse_args()
    if args.open_bundle is None and not 1 <= args.rounds <= 3:
        cli.error("the original rehearsal uses one to three rounds")
    run(**vars(args))
