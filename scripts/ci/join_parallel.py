"""One disposable trainer joins an existing private schema 5 rehearsal through Holochain.

Run from the checkout. Supply an unused work/ path and a token for the isolated
synchronization app. The original policy digest comes from trusted setup. This
command never provisions a conductor, accepts a participant list or imports a
checkpoint. Keep this process alive until it reports the verified V3 install.
"""
from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

from velveteen.catalog import SPLITS
from velveteen.coordination import profiles_by_id
from velveteen.dataset import load_prepared_dataset
from velveteen.generations import _id
from velveteen.holochain_bridge import HolochainClient
from velveteen.identity import create_identity
from velveteen.learning_control import LearningControl
from velveteen.parallel_network import discover, wait_for
from velveteen.peer_transport import _peer_profile

ROOT = Path(__file__).resolve().parents[2]


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, required=True, help="new private directory below work/")
    cli.add_argument("--pin", required=True, help="trusted original schema 3 policy digest")
    cli.add_argument("--admin-port", type=int, required=True)
    cli.add_argument("--app-port", type=int, required=True)
    cli.add_argument("--token", type=Path, required=True, help="local restricted app token file")
    cli.add_argument("--alice", type=Path, required=True, help="local verified Alice split")
    cli.add_argument("--readers", type=Path, required=True, help="local prepared McGuffey and Aesop splits")
    cli.add_argument("--dashboard-port", type=int, default=8030)
    cli.add_argument("--application-ready-timeout", type=int, default=1800, metavar="SECONDS")
    cli.add_argument("--rehearsal", help="name of this isolated disposable trial")
    cli.add_argument("--test-consent", choices=["YES"], help="automate this device's own dashboard consent")
    a = cli.parse_args(argv)
    if a.rehearsal is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,62}", a.rehearsal):
        cli.error("choose a short rehearsal name using letters, numbers, hyphens or underscores")
    if a.test_consent and not a.rehearsal:
        cli.error("--test-consent YES requires a named disposable --rehearsal")
    ports = [a.admin_port, a.app_port]
    if a.dashboard_port or not a.test_consent:
        ports.append(a.dashboard_port)
    if len(set(ports)) != len(ports) or any(p in (8888, 8889) or not 1024 <= p <= 65535 for p in ports):
        cli.error("use distinct non-pilot loopback ports between 1024 and 65535")
    if not _id(a.pin) or not 1 <= a.application_ready_timeout <= 86400:
        cli.error("supply the original sha256: pin and a positive timeout of at most one day")
    a.root = a.root.absolute()
    work = ROOT / "work"
    if (a.root == work or not a.root.is_relative_to(work) or ".." in a.root.parts
            or a.root.is_symlink() or a.root.exists() or a.root.resolve() != a.root):
        cli.error("use a new path below this checkout's ignored work/ directory without symlinks")
    a.alice, a.readers = a.alice.resolve(), a.readers.resolve()
    return a


@dataclass
class Rehearsal:
    client: HolochainClient
    registry: object
    dashboard_port: int
    timeout: int
    automate: bool

    def authorize(self, node, request):
        initial = node.control.current()
        if initial["enabled"]:
            raise ValueError("the new learner must be stopped before consent")
        print(f"Local rehearsal dashboard http://127.0.0.1:{node.web.server_port}", flush=True)
        if self.automate:
            # One request only. Never retry a write after a timeout or an operator Stop.
            if not request(node, {"confirm_share": True})["enabled"]:
                raise InterruptedError("rehearsal consent was withheld")
        else:
            print("Review sharing and select Train Velveteen now to offer one lesson.", flush=True)
            def enabled():
                current = node.control.current()
                if current["id"] != initial["id"] and not current["enabled"]:
                    raise InterruptedError("operator stopped the rehearsal")
                return current["enabled"]
            wait_for("local dashboard consent", enabled, self.timeout, interval=.25)
        if node.control.is_set():
            raise InterruptedError("operator stopped the rehearsal")


def check_completion(root, registry, agent):
    """Compare the late participant's report with its locally replayed certificates."""
    report = json.loads((root/"measurement.json").read_bytes())
    state = registry.checked_training_state()
    chain = state["history"]
    if len(chain) != 3 or len(report["rounds"]) != 1 or report["agent"] != agent:
        raise ValueError("incomplete late participation")
    _, tip = registry.replay(chain)
    inherited, row = report["inherited"], report["rounds"][0]
    parent = chain[1]["manifest"]
    control = LearningControl(registry.path)
    if (inherited["generation"] != 2 or inherited["model"] != parent["model_id"]
            or inherited["education"] != parent["education"] or inherited["bytes"] <= 0
            or row["generation"] != 3 or not _id(row.get("contribution"))
            or any(tip[k] != state["active"][k] for k in ("model_id", "weight_hash", "education"))
            or (row["model"], row["weight_hash"]) != (tip["model_id"], tip["weight_hash"])
            or report["stopped"] is not True or not control.is_set() or not control.pause.is_file()
            or control.current().get("agent") != agent):
        raise ValueError("late contribution, checkpoint or durable Stop evidence is missing")
    return report


def join(a, prepare, actor):
    for reader, expected in SPLITS.items():
        path = a.alice if reader == "pg-alice-11" else a.readers/reader
        if load_prepared_dataset(path).manifest["dataset_id"] != expected:
            raise ValueError("prepared reader differs from the approved offline split")
    with closing(HolochainClient(admin_url=f"ws://127.0.0.1:{a.admin_port}",
                    app_url=f"ws://127.0.0.1:{a.app_port}", token_file=a.token, checkpoint_sync=True)) as client:
        registry = wait_for("pinned committee", lambda: discover(client, a.pin, a.root/"active.json"),
                            a.application_ready_timeout, interval=3)
        policy = registry.network.education
        if (policy["previous"] != a.pin or policy["generation"] != 0 or len(policy["issuers"]) != 1
                or "prefix_index_v1" in policy):
            raise ValueError("expected the pinned single-issuer schema 5 synchronization trial")
        registry.replay([])  # Verify the original pair's handover before publishing any profile.
        # This DNA only indexes by Ed25519 ID. A single global read checks whether
        # the conductor author has previously bound a different identity.
        author = client.local_agent_pubkey()
        if any(row.get("holochain_agent_pubkey") == author for row in client.list_peer_profiles()):
            raise ValueError("use a fresh isolated Holochain agent")
        a.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        evaluation = prepare(a.root/"evaluation")
        if tuple(load_prepared_dataset(p).manifest["dataset_id"] for p in evaluation) != registry.network.evaluation_datasets:
            raise ValueError("the pinned evaluation sets differ from this installation")
        key = a.root/"agent"
        agent = create_identity(key)["agent_id"]
        if profiles_by_id(client, [agent]):
            raise ValueError("unexpected existing identity binding")
        client.publish_peer_profile(_peer_profile(identity_path=key, holochain_agent_pubkey=author))
        own = wait_for("own profile", lambda: profiles_by_id(client, [agent]).get(agent),
                       a.application_ready_timeout, interval=3)
        if own["holochain_agent_pubkey"] != author:
            raise ValueError("Holochain bound a different author")
        rehearsal = Rehearsal(client, registry, a.dashboard_port, a.application_ready_timeout,
                              a.test_consent == "YES" and bool(a.rehearsal))
        # Only the issuer uses the population argument. This trainer discovers its window.
        actor(path=a.root, port=a.admin_port, role="train", pin=a.pin, seed=None, evaluation=evaluation,
              alice=a.alice, readers=a.readers, workers=0, rounds=3, late=2, rehearsal=rehearsal)
        result = check_completion(a.root, registry, agent)
        print("Verified V2 inheritance, V3 submission and activation, and persistent Stop.", flush=True)
        return result


def main(argv=None):
    args = parse(argv)
    # The test harness uses source-local imports on both forkserver and standalone launches.
    ci = str(ROOT/"scripts"/"ci")
    if ci not in sys.path:
        sys.path.insert(0, ci)
    from parallel_actor import actor
    from run_parallel import prepare
    return join(args, prepare, actor)


if __name__ == "__main__":
    try:
        main()
    except InterruptedError:
        sys.exit("Rehearsal stopped. No training restart requested.")
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Rehearsal failed ({type(error).__name__}). Check the isolated app, pin and local materials.")
