"""Small Holochain-only discovery trial. Requires a private loopback Kitsune bootstrap/relay."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import secrets
import socket
import time

from run_native_peer_exchange import (
    REPO_ROOT, LEARNING_HAPP, sandbox_command, start_sandbox_process,
    stop_sandbox_conductor, wait_for_port,
)
from velveteen import coordination as hc, discovery, enrollment as en
from velveteen.holochain_bridge import HolochainClient, issue_app_token
from velveteen.identity import create_identity
from velveteen.synchronization import SyncPolicy


def run(root, bundle, port, bootstrap):
    if not __debug__:
        raise RuntimeError("run the discovery trial with assertions enabled")
    runner_sha256 = sha256(Path(__file__).read_bytes()).hexdigest()
    if (not root.is_relative_to((REPO_ROOT / "work").resolve())
            or not bundle.is_relative_to((REPO_ROOT / "work").resolve())
            or bundle.name != "velveteen_sharded_v1.happ"):
        raise ValueError("use a fresh ignored test directory and the experimental bundle")
    if not 1024 <= port <= 65530 or not 1024 <= bootstrap <= 65535 or port <= bootstrap < port + 6:
        raise ValueError("use unprivileged, disjoint ports")
    for offset in range(6):
        with socket.socket() as test:
            test.bind(("127.0.0.1", port + offset))
    with socket.create_connection(("127.0.0.1", bootstrap), timeout=2):
        pass
    root.mkdir(exist_ok=False, parents=True, mode=0o700)
    started = time.monotonic()
    events = []
    network = "velveteen-sharded-v1-" + secrets.token_hex(16)
    uri = f"http://127.0.0.1:{bootstrap}/"

    def event(label, **fields):
        events.append({"event": label, "seconds": round(time.monotonic() - started, 3), **fields})
        print(events[-1], flush=True)

    def wait(label, observe, timeout=180):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = observe()
            if value:
                return value
            time.sleep(2)
        raise TimeoutError(label)

    def start(stack, name, admin):
        path = root / name
        (path / "conductors").mkdir(parents=True)
        cmd = sandbox_command(path, network_seed=network, admin=admin, app=admin + 1)
        # Reuse the sandbox helper while forcing the private test bootstrap and hApp.
        # Iroh itself appends the relay path. Supplying it here would dial /relay/relay.
        cmd[cmd.index(str(LEARNING_HAPP)):] = [str(bundle), "network", "--bootstrap", uri, "quic", uri]
        stream = stack.enter_context((path / "service.log").open("x"))
        process = start_sandbox_process(cmd, path, stream)
        stack.callback(stop_sandbox_conductor, process, path)
        wait_for_port(process, admin)
        token = path / "token"
        issue_app_token(admin_url=f"ws://127.0.0.1:{admin}", app_id="velveteen_network",
                        app_port=admin + 1, output_path=token)
        client = HolochainClient(admin_url=f"ws://127.0.0.1:{admin}", app_url=f"ws://127.0.0.1:{admin+1}",
                                 token_file=token, discovery_session=True)
        stack.callback(client.close)
        key = path / "agent"
        agent = create_identity(key)["agent_id"]
        assert discovery.register(client, key) == agent
        event(name + " keyed registration")
        return client, key, agent

    with ExitStack() as stack:
        issuer, issuer_key, registrar = start(stack, "issuer", port)
        applicant, key, participant = start(stack, "applicant", port+2)
        observer, _, _ = start(stack, "observer", port+4)
        # A local, independent dual-signature trust fixture. Neither endorsing
        # validator runs as a participant in this index-only experiment.
        from velveteen.education import policy_for
        raw = json.loads((REPO_ROOT / "evidence/continuous-education-v1/network.json").read_text())["policy"]
        founders = [root / "authority-a", root / "authority-b"]
        members = sorted(create_identity(path)["agent_id"] for path in founders)
        raw.update(members=members, education_policy=policy_for(members))
        old = SyncPolicy.parse(raw)
        body = en.proposal(old, old.seed, [registrar], rate_seconds=3600, replicas=1)
        approvals = [en.endorse(old, old.seed, body, path) for path in founders]
        charter = en.upgrade(old, body, approvals).export()

        def policy():
            return SyncPolicy.parse(charter).education

        hc.apply(applicant, policy(), key, 0)
        event("application posted")
        def find_prefix(reader, address):
            cursor = "0"
            for _ in range(16):
                result = discovery.page(reader, address, cursor)
                if result.rows and not result.pending:
                    return cursor
                cursor = result.next_prefix
            return None

        def observe():
            cursor = find_prefix(issuer, hc.application_index(policy(), 0, registrar))
            if cursor is None:
                return None
            result, signed = hc.pending_page(issuer, policy(), issuer_key, 0, registrar, cursor)
            return next(iter(signed.values()), None) if not result.pending else None

        found = wait("keyed applicant", observe)
        subject_id = found["body"]["agent"]
        event("issuer verified bound request")
        assert hc.grant(issuer, policy(), issuer_key, 0, subject_id)
        proof = wait("lease", lambda: en.fetch(applicant, policy(), participant, 0))
        en.verify(policy(), participant, 31, proof)
        event("applicant verified lease")
        assert not en.fetch(applicant, policy(), participant, 32)
        assert not hc.grant(issuer, policy(), issuer_key, 0, subject_id)
        event("expired lease absent and duplicate grant suppressed")
        active = old.seed
        subject = active["model_id"]
        addr = discovery.directory(policy(), "providers", subject)
        discovery.publish(applicant, addr, participant, {"lease": proof, "id": subject})
        cursor = wait("provider announcement", lambda: find_prefix(observer, addr))
        providers = wait("verified provider", lambda: discovery.authorized_page(
            observer, policy(), "providers", active, cursor)[1])
        assert [r["key"] for r in providers] == [participant]
        event("observer verified provider")
        # A single test publisher fills one address. These are artificial index
        # rows, never identities, contributions, memberships or training evidence.
        address = en.digest(["split fixture", network])
        keys = ["sha256:a" + str(i) + "0" * 62 for i in range(9)]
        for i, index in enumerate(keys):
            assert discovery.publish(applicant, address, index, {"fixture": i})
        event("nine synthetic announcements published by one author")
        def scan():
            parent = discovery.page(observer, address, "a")
            child = discovery.page(observer, address, "a8")
            if parent.pending or child.pending or not parent.split:
                return None
            return (parent, child) if (len(parent.rows), len(child.rows)) == (8, 1) else None
        parent, child = wait("independent adaptive split", scan)
        assert [item["key"] for item in parent.rows + child.rows] == keys
        assert parent.next_prefix == "a0" and child.next_prefix == "a9"
        event("observer reconstructed all rows", parent_rows=len(parent.rows), child_rows=len(child.rows))
        assert hc.revoke(issuer, policy(), issuer_key, 0, subject_id)
        wait("refusal", lambda: hc.nonrenewal(applicant, policy(), 0, participant) == 0)
        event("nonrenewal evidence visible")
        notice = discovery.lookup(applicant, hc.topic("nonrenewal", en.digest(policy()), participant), registrar)
        report = {"scope": "3 local conductors, 1 applicant, 1 registrar, 1 observer, 0 training steps",
                  "events": events, "happ_sha256": sha256(bundle.read_bytes()).hexdigest(),
                  "runner_sha256": runner_sha256, "nonrenewal": notice["body"]["nonrenewal_v1"],
                  "charter": charter, "participant": participant, "lease": proof}
        (root / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--bundle", required=True, type=Path)
    cli.add_argument("--bootstrap", required=True, type=int)
    cli.add_argument("--port", type=int, default=35500)
    args = cli.parse_args()
    run(args.root.resolve(), args.bundle.resolve(), args.port, args.bootstrap)
