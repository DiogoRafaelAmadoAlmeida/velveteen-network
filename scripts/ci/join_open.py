"""Join an isolated open-training network after its first certified generation.

Use a dedicated local sharded hApp and the original trusted policy digest.
All enrollment, history and checkpoint data arrive through Holochain. A new
participant starts stopped. Repeat with --resume to preserve this identity
and its existing dashboard preference. No seed, remote peer URL or roster
is accepted.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import signal
import sys
import time

from velveteen import coordination, discovery, enrollment, open_admission
from velveteen.catalog import SPLITS
from velveteen.checkpoint_sync import _durable_json
from velveteen.dataset import load_prepared_dataset
from velveteen.generations import _id
from velveteen.holochain_bridge import HolochainClient
from velveteen.identity import agent_id_from_public_key, create_identity, load_identity, public_key_bytes
from velveteen.learning_control import exclusive
from velveteen.open_registry import OpenRegistry
from velveteen.open_training import OpenChannel, serve
from velveteen.parallel_network import discover, wait_for
from velveteen.peer_transport import PROFILE_LIFETIME_SECONDS

ROOT = Path(__file__).resolve().parents[2]
MARKER = "open-trainer.json"
DOMAIN = "velveteen-open-trainer-v1"


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True, help="private participant directory below work/")
    cli.add_argument("--resume", action="store_true", help="reuse a participant created by this command")
    cli.add_argument("--pin", required=True, help="independently trusted original schema 3 policy digest")
    cli.add_argument("--token", type=Path, required=True, help="restricted local token for the isolated sharded hApp")
    cli.add_argument("--admin-port", type=int, required=True)
    cli.add_argument("--app-port", type=int, required=True)
    cli.add_argument("--dashboard-port", type=int, default=8030)
    cli.add_argument("--alice", type=Path, required=True, help="offline prepared Alice split")
    cli.add_argument("--readers", type=Path, required=True, help="offline McGuffey and Aesop split directory")
    cli.add_argument("--timeout", type=int, default=1200, help="seconds per Holochain wait")
    a = cli.parse_args(argv)
    ports = (a.admin_port, a.app_port, a.dashboard_port)
    if len(set(ports)) != 3 or any(p in (8888, 8889) or not 1024 <= p <= 65535 for p in ports):
        cli.error("choose distinct, unprivileged loopback ports outside the pilot")
    if not _id(a.pin) or not 1 <= a.timeout <= 86400:
        cli.error("supply the original sha256: digest and a timeout from 1 to 86400 seconds")
    a.root = a.root.absolute()
    work = ROOT / "work"
    if (not a.root.is_relative_to(work) or a.root == work or ".." in a.root.parts
            or a.root.resolve() != a.root or a.root.is_symlink()):
        cli.error("use a named directory below this checkout's work/ without symlinks")
    if a.resume:
        if (not a.root.is_dir() or a.root.stat().st_mode & 0o077
                or not (a.root / MARKER).is_file() or not (a.root / "agent").is_file()
                or any(p.is_symlink() for p in a.root.iterdir())):
            cli.error("resume requires the original private directory, identity and launcher record")
    elif a.root.exists():
        cli.error("choose an unused directory or use --resume for the original participant")
    a.alice, a.readers = a.alice.resolve(), a.readers.resolve()
    return a


def _materials(a):
    for reader, expected in SPLITS.items():
        alice = reader == "pg-alice-11"
        source = a.alice if alice else a.readers / reader
        if load_prepared_dataset(source).manifest["dataset_id"] != expected:
            raise ValueError("unapproved offline reader")
        # start_dashboard preserves existing local cache links. Never let a
        # stale link silently select a different source after this check.
        cached = a.root / "material" / ("alice" if alice else reader)
        if (cached.exists() or cached.is_symlink()) and cached.resolve() != source.resolve():
            raise ValueError("changed local reader binding")


def _identity(a, client, registry):
    key, marker = a.root / "agent", a.root / MARKER
    author = wait_for("own Holochain author", client.local_agent_pubkey, a.timeout)
    if not a.resume:
        create_identity(key)
    secret = load_identity(key)
    agent = agent_id_from_public_key(public_key_bytes(secret))
    binding = dict(pin=a.pin, policy=registry.policy, author=author, agent=agent)
    record = dict(binding=binding, signature=enrollment.sign(secret, DOMAIN, binding))
    if a.resume:
        if json.loads(marker.read_text()) != record:
            raise ValueError("identity, local conductor or pinned authority changed")
        if registry.path.exists():
            registry.checked_training_state()
    else:
        _durable_json(marker, record)

    def profile():
        own = coordination.profiles_by_id(client, [agent]).get(agent)
        if own and own["holochain_agent_pubkey"] != author:
            raise ValueError("unexpected keyed Holochain author")
        if own and own["expires_at_unix_seconds"] > time.time() + PROFILE_LIFETIME_SECONDS // 2:
            return own
        return None

    # A successful empty read means registration is needed. A timeout does
    # not establish absence and must not trigger a write.
    current, = wait_for("initial keyed profile read", lambda: (profile(),), a.timeout)
    if not current:
        try:
            if discovery.register(client, key) != agent:
                raise ValueError("keyed profile identity changed")
        except (RuntimeError, TimeoutError) as error:
            if not any(w in str(error).lower() for w in ("timeout", "timed out", "unresponsive")):
                raise
            # The write may have succeeded. Confirm the binding without replaying it.
        wait_for("own signed Holochain binding", profile, a.timeout, interval=3)
    return key


def join(a, prepare, start_dashboard):
    _materials(a)
    with ExitStack() as stack:
        client = HolochainClient(admin_url=f"ws://127.0.0.1:{a.admin_port}", app_url=f"ws://127.0.0.1:{a.app_port}",
                                 token_file=a.token, checkpoint_sync=True, discovery_session=True)
        stack.callback(client.close)
        registry = wait_for("pinned open-training authority", lambda: discover(
            client, a.pin, a.root / "active.json", registry_type=OpenRegistry), a.timeout, interval=3)
        if registry.education["previous"] != a.pin:
            raise ValueError("original policy digest mismatch")
        open_admission._check_policy(registry.education)
        registry.replay([])
        if not a.resume:
            a.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        stack.enter_context(exclusive(a.root / "open-trainer.lock"))
        base = a.root / "evaluation"
        evaluation = [base / "reading", base / "knowledge"] if a.resume else prepare(base)
        if tuple(load_prepared_dataset(p).manifest["dataset_id"] for p in evaluation) != registry.network.evaluation_datasets:
            raise ValueError("local holdouts differ from the pinned evaluation datasets")
        key = _identity(a, client, registry)
        channel = OpenChannel(client, key, registry, timeout=a.timeout)
        stack.callback(channel.transfer.close)
        channel.transfer.start(client)
        learner, _ = start_dashboard(channel, evaluation, a.alice, a.readers, stack, manual_port=a.dashboard_port)
        if learner.control.is_set():
            print("Training is stopped. Review sharing on the local dashboard and select Train Velveteen now.",
                  flush=True)
        else:
            print("Resuming under this identity's existing dashboard consent.", flush=True)
        return serve(channel, learner)


def main(argv=None):
    args = parse(argv)
    # The existing dashboard and evaluation helpers use source-local imports.
    for folder in ("ci", "language"):
        path = str(ROOT / "scripts" / folder)
        if path not in sys.path:
            sys.path.insert(0, path)
    from education_material import prepare
    from parallel_actor import start_dashboard
    return join(args, prepare, start_dashboard)


if __name__ == "__main__":
    def shutdown(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, shutdown)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Open trainer closed. The existing dashboard preference is preserved.")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Could not run the open trainer ({type(error).__name__}). Check the app, pin, state and readers.")
