"""Offline, synthetic signed manifests. No training, networking or production keys."""
import argparse
import json
from pathlib import Path
import tempfile
import time

from velveteen import authority as ac, authority_history as history, education, enrollment
from velveteen.dataset import canonical_json
from velveteen.enrollment import digest, sign
from velveteen.identity import create_identity, load_identity
from velveteen.synchronization import SyncPolicy, _model_id

ROOT = Path(__file__).resolve().parents[2]
RULES = digest(["synthetic-history-only", 5])


def advance(parent):
    child = {k: parent[k] for k in ("version", "architecture", "tokenizer_id")}
    height = parent["generation"] + 1
    child.update(generation=height, parent_model_id=parent["model_id"], rules=RULES,
                 weight_hash=digest(["synthetic", height]), education={"tokens": height * 128})
    child["model_id"] = _model_id(child)
    return child


def check(parent, child):
    if advance(parent) != child:
        raise ValueError("unexpected synthetic transition")


def benchmark(depth, root):
    fixture = json.loads((ROOT / "evidence/continuous-education-v1/network.json").read_text())["policy"]
    keys = [root / f"validator-{i}" for i in range(2)]
    members = sorted(create_identity(k)["agent_id"] for k in keys)
    fixture.update(members=members, education_policy=education.policy_for(members))
    original = SyncPolicy.parse(fixture)
    anchor = original.seed
    body = enrollment.proposal(original, anchor, [create_identity(root / "issuer")["agent_id"]])
    policy = enrollment.upgrade(original, body, [enrollment.endorse(original, anchor, body, k) for k in keys])
    voters = {}
    for i in range(6):
        path = root / f"reviewer-{i}"
        voters[create_identity(path)["agent_id"]] = path
    charter = ac.proposal(policy, anchor, voters, rules=RULES, summaries=True)
    endorsements = [ac.endorse(policy, anchor, charter, k) for k in keys]
    def fresh():
        return ac.Authority(policy, charter, endorsements, rules=RULES)
    auth = fresh()
    signer_keys = {a: load_identity(path) for a, path in voters.items()}
    archive = root / "synthetic.jsonl"
    def archived():
        with archive.open("rb") as stream:
            for line in stream:
                yield json.loads(line)

    started = time.monotonic()
    child = anchor
    with archive.open("xb") as stream:
        for i in range(1, depth+1):
            parent, child = child, advance(child)
            statement = auth.statement(parent, "final", 0, digest(child))
            # Generate fixtures directly. Only the verification, storage and
            # attestation paths are timed, without per-ballot fsync or training.
            panel = auth.panel(parent, "final", 0)
            signatures = sorted(sign(signer_keys[a], ac.BALLOT, statement) for a in panel[:3])
            cert = {"statement": statement, "signatures": signatures}
            stream.write(canonical_json({"manifest": child, "certificate": cert}) + b"\n")
    built = time.monotonic()
    if auth.verify_chain(anchor, archived(), check) != child:
        raise ValueError("synthetic replay mismatch")
    replayed = time.monotonic()
    proofs = [history.attest(auth, parent, child, voters[a]) for a in panel[:3]]
    data = canonical_json(history.snapshot(auth, parent, child, cert, proofs))
    reader = fresh()
    begin = time.monotonic()
    if reader.restore_snapshot(anchor, json.loads(data), check) != child:
        raise ValueError("synthetic summary mismatch")
    restored = time.monotonic()
    pos = depth // 2
    path = history.proof(archived(), 0, pos)
    row = next(r for r in archived() if r["manifest"]["generation"] == pos)
    history.verify_inclusion(reader, row["manifest"], path)
    return {"synthetic_depth": depth, "real_training": False, "conductor_count": 0,
            "fixture_seconds": built-started, "archive_bytes": archive.stat().st_size,
            "replay_seconds": replayed-built, "summary_bytes": len(data),
            "summary_verify_seconds": restored-begin, "summary_read_only": reader.summary_only,
            "inclusion_generation": pos, "sibling_hashes": len(path),
            "archive_proof_seconds": time.monotonic()-restored}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--depth", type=int, default=10_000)
    args = cli.parse_args()
    if not 2 <= args.depth <= 10_000:
        cli.error("choose a synthetic depth of 2 to 10,000")
    with tempfile.TemporaryDirectory() as work:
        print(json.dumps(benchmark(args.depth, Path(work)), indent=2))
