"""Three authorities and successive disposable newcomers. All protocol messages travel through the synchronization hApp."""
import argparse
import json
import secrets
import socket
import time
from pathlib import Path

from run_dynamic_contributors import Node, wait, REPO_ROOT
from velveteen import enrollment as en, coordination as hc
from velveteen.education import policy_for
from velveteen.synchronization import SyncPolicy


def run(root, port, applicants, keep_online=False):
    root.mkdir(exist_ok=False, parents=True, mode=0o700)
    for offset in range(2*(3+applicants)):
        with socket.socket() as test:
            test.bind(("127.0.0.1", port+offset))
    nodes = []
    network = "velveteen-control-" + secrets.token_hex(16)
    events = []
    started = time.monotonic()

    def event(label):
        events.append({"event": label, "seconds": round(time.monotonic()-started, 2)})
        print(events[-1], flush=True)

    def add(name, index=None):
        n = Node(root/name, port+2*(len(nodes) if index is None else index), network)
        nodes.append(n)
        event(name+" registered")
        return n

    try:
        a, b, issuer = [add(name) for name in ("validator-a","validator-b","issuer")]
        # Shared fixture inputs are local bootstrap trust settings. No model is activated.
        members = sorted([a.agent, b.agent])
        raw = json.loads((REPO_ROOT/"evidence/continuous-education-v1/network.json").read_text())["policy"]
        raw.update(members=members, education_policy=policy_for(members))
        pin = en.digest(raw)
        for voter in (a,b):
            old = SyncPolicy.parse(raw)
            body = en.proposal(old, old.seed, [issuer.agent], rate_seconds=3600)
            hc.endorse(voter.client, old, old.seed, body, voter.key)
            event(voter.path.name+" posted endorsement")
            if voter is a:
                assert hc.discover(a.client, pin) is None
        authorized = wait("governance on registrar", lambda: hc.discover(issuer.client, pin), 300)
        event("issuer verified policy")
        grants = {}
        for i in range(applicants):
            applicant = add(f"newcomer-{i+1}", 3+i)
            participant = wait("policy on newcomer", lambda: hc.discover(applicant.client, pin), 300)
            assert authorized == participant and applicant.agent not in str(participant.export())
            event("newcomer verified policy")
            hc.apply(applicant.client, participant.education, applicant.key, 0)
            event("application posted")
            p = authorized.education
            # The harness selects the appropriate inbox shard, then verifies its actual DHT contents.
            visible = wait("application", lambda: hc.pending(issuer.client, p, issuer.key, 0,
                           int(applicant.agent[7], 16)).get(applicant.agent), 300)
            assert applicant.agent not in grants
            subject = visible["body"]["agent"]
            hc.grant(issuer.client, p, issuer.key, 0, subject)
            proof = wait("lease", lambda: en.fetch(applicant.client, participant.education, applicant.agent, 0), 300)
            event("newcomer verified grant")
            en.verify(participant.education, applicant.agent, 31, proof)
            grants[subject] = proof
            if i+1 < applicants and not keep_online:
                nodes.pop().close()
        assert len(grants) == applicants
        if keep_online:
            # Check every signed binding from the issuer's DHT view before reporting the count.
            from velveteen.peer_transport import _profile_map
            expected = {node.agent for node in nodes}
            wait("all current profiles", lambda: expected <= set(_profile_map(issuer.client.list_peer_profiles())), 480)
            assert all(node.conductor.poll() is None for node in nodes)
            event(f"{len(nodes)} live conductors with unique profiles")
        hc.revoke(issuer.client, p, issuer.key, 0, subject)
        wait("nonrenewal", lambda: hc.nonrenewal(applicant.client, participant.education, 0, applicant.agent) == 0, 300)
        event("newcomer verified signed nonrenewal")
        assert en.fetch(applicant.client, participant.education, applicant.agent, 32) is None
        report = {"scope": "control-plane only, no trained generation", "events": events,
                  "trust_pin": pin, "policy": participant.export(), "agent": applicant.agent, "lease": proof,
                  "grants": grants, "max_concurrent_conductors": len(nodes)}
        (root/"result.json").write_text(json.dumps(report,indent=2)+"\n")
    finally:
        for node in reversed(nodes):
            node.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--port", type=int, default=32260)
    cli.add_argument("--applicants", type=int, choices=range(1,10), default=1)
    cli.add_argument("--keep-online", action="store_true", help="retain earlier applicants through the final profile check")
    args = cli.parse_args()
    run(args.root.resolve(), args.port, args.applicants, args.keep_online)
