"""Protocol 4. Legacy single-issuer grants and explicitly endorsed prefix-index quorums."""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing

from cryptography.exceptions import InvalidSignature

from .catalog import CATALOG_HASH, SPLITS
from .dataset import canonical_json, sha256_bytes
from .generations import _id, signing_record
from .identity import agent_id_from_public_key, load_identity, public_key_bytes, verify_signature

VERSION = "velveteen-enrollment-v1"


def digest(value):
    return "sha256:" + sha256_bytes(canonical_json(value))


def sign(key, domain, body):
    public = public_key_bytes(key)
    return public.hex() + key.sign(domain.encode() + b"\n" + canonical_json(body)).hex()


def signer(proof, domain, body):
    if not isinstance(proof, str) or len(proof) != 192 or proof.lower() != proof:
        raise ValueError("invalid signature encoding")
    raw = bytes.fromhex(proof)
    try:
        verify_signature(raw[:32], raw[32:], domain.encode() + b"\n" + canonical_json(body))
    except InvalidSignature as exc:
        raise ValueError("invalid authorization signature") from exc
    return agent_id_from_public_key(raw[:32])


def proposal(previous, active, issuers, *, duration=32, quota=256, rate_seconds=None, replicas=None):
    from .education import VERSION as LEGACY
    if not previous.education or previous.education["version"] != LEGACY:
        raise ValueError("transition requires an existing schema 3 policy")
    return {"version": VERSION, "previous": digest(previous.export()), "catalog": CATALOG_HASH,
            "anchor": active["model_id"], "generation": active["generation"],
            "validators": sorted(previous.members), "issuers": sorted(issuers),
            "epoch_length": duration, "grants_per_issuer": quota,
            **({"issuance_period_seconds": rate_seconds} if rate_seconds is not None else {}),
            **({"prefix_index_v1": replicas} if replicas is not None else {}),
            "retention_tolerance": previous.education["retention_tolerance"]}


def check_proposal(previous, body):
    ids = body["issuers"]
    generation = body["generation"]
    period = body.get("issuance_period_seconds")
    replicas = body.get("prefix_index_v1")
    if replicas is not None and (type(replicas) is not int or replicas not in (1, 3, 4)
                                 or not isinstance(ids, list) or len(ids) < replicas or period is None):
        raise ValueError("sharded enrollment requires a signed rate and 1, 3 or 4 designated issuers")
    if period is not None and (type(period) is not int or not 1 <= period <= 86400):
        raise ValueError("invalid issuance rate period")
    if (type(generation) is not int or generation < 0 or not _id(body["anchor"])
            or generation == 0 and body["anchor"] != previous.seed["model_id"]
            or not isinstance(ids, list) or not 1 <= len(ids) <= 64 or not all(map(_id, ids))
            or len(set(ids)) != len(ids) or set(ids) & previous.members
            or type(body["epoch_length"]) is not int or not 1 <= body["epoch_length"] <= 256
            or type(body["grants_per_issuer"]) is not int or not 1 <= body["grants_per_issuer"] <= 65536
            or len(previous.evaluation_datasets) != 2 or set(previous.evaluation_datasets) & set(SPLITS.values())
            or canonical_json(body) != canonical_json(proposal(previous, {"generation": generation,
                "model_id": body["anchor"]}, ids, duration=body["epoch_length"], quota=body["grants_per_issuer"],
                rate_seconds=period, replicas=replicas))):
        raise ValueError("invalid enrollment transition or catalog")


def endorse(previous, active, body, identity):
    check_proposal(previous, body)
    key = load_identity(identity)
    if (agent_id_from_public_key(public_key_bytes(key)) not in previous.members
            or (active["generation"], active["model_id"]) != (body["generation"], body["anchor"])):
        raise ValueError("only a pinned validator at the transition parent can authorize")
    proof = sign(key, "velveteen-transition-v1", body)
    return signing_record(identity, body["anchor"], "transition", proof)


def upgrade(previous, body, proofs):
    from .synchronization import SyncPolicy
    return SyncPolicy.parse({**previous.export(), "schema": 4,
        "education_policy": {**body, "legacy": previous.education, "endorsements": sorted(proofs)}})


def verify_policy(raw):
    from .synchronization import SyncPolicy
    policy = dict(raw["education_policy"])
    legacy, proofs = policy.pop("legacy"), policy.pop("endorsements")
    if not isinstance(legacy, dict) or "legacy" in legacy:
        raise ValueError("invalid legacy policy")
    previous = SyncPolicy.parse({**raw, "schema": 3, "education_policy": legacy})
    check_proposal(previous, policy)
    if (not isinstance(proofs, list) or len(proofs) != 2 or proofs != sorted(proofs)
            or {signer(p, "velveteen-transition-v1", policy) for p in proofs} != previous.members):
        raise ValueError("two different original validators must authorize transition")


def current(policy, parent):
    if policy.get("version") != VERSION:
        return policy
    if parent["generation"] < policy["generation"]:
        return policy["legacy"]
    if parent["generation"] == policy["generation"] and parent["model_id"] != policy["anchor"]:
        raise ValueError("transition conflicts with verified parent")
    return policy


def epoch(policy, generation):
    if type(generation) is not int or generation < policy["generation"]:
        raise ValueError("generation precedes enrollment")
    return (generation - policy["generation"]) // policy["epoch_length"]


def issuer(policy, agent):
    if not _id(agent):
        raise ValueError("invalid participant ID")
    choices = policy["issuers"]
    return choices[int(digest([policy["previous"], agent])[7:], 16) % len(choices)]


def registrars(policy, agent):
    """Fixed across epochs so a refusal cannot be bypassed by waiting for rotation."""
    primary = issuer(policy, agent)
    ring = policy["issuers"]
    start = ring.index(primary)
    return [ring[(start + i) % len(ring)] for i in range(policy.get("prefix_index_v1", 1))]


def threshold(policy):
    return {1: 1, 3: 2, 4: 3}[policy.get("prefix_index_v1", 1)]


def statement(policy, agent, generation):
    if agent in policy["validators"] or agent in policy["issuers"]:
        raise ValueError("reserved authority identity")
    return {"network": digest(policy), "epoch": epoch(policy, generation), "agent": agent,
            "issuer": issuer(policy, agent), "role": "contributor"}


def request(policy, identity, generation):
    key = load_identity(identity)
    agent = agent_id_from_public_key(public_key_bytes(key))
    body = statement(policy, agent, generation)
    return {"body": body, "signature": sign(key, "velveteen-join-v1", body)}


def verify(policy, agent, generation, proof):
    if agent in policy["validators"] and proof == "validator":
        return
    body = statement(policy, agent, generation)
    count = threshold(policy)
    if not isinstance(proof, str) or len(proof) != 192 * count:
        raise ValueError("invalid membership proof length")
    parts = [proof[i:i+192] for i in range(0, len(proof), 192)]
    signers = {signer(part, "velveteen-lease-v1", body) for part in parts}
    if parts != sorted(parts) or len(signers) != count or not signers <= set(registrars(policy, agent)):
        raise ValueError("unauthorized membership issuer or insufficient quorum")


def authorize(policy, identity, generation, application, *, revoke=False):
    """One durable, serializable issuer journal. Revocation blocks all subsequent grants."""
    key = load_identity(identity)
    who = agent_id_from_public_key(public_key_bytes(key))
    agent = application if revoke else application["body"]["agent"]
    body = statement(policy, agent, generation)
    if who not in registrars(policy, agent):
        raise ValueError("wrong registrar for participant")
    if not revoke and (canonical_json(body) != canonical_json(application["body"])
            or signer(application["signature"], "velveteen-join-v1", body) != agent):
        raise ValueError("stale or unauthorized enrollment request")
    journal = identity.resolve().with_name(identity.name + ".enrollment.sqlite3")
    network, interval = body["network"], body["epoch"]
    with closing(sqlite3.connect(journal, timeout=5)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS leases (network TEXT, epoch INTEGER, agent TEXT, proof TEXT, "
                   "PRIMARY KEY(network,epoch,agent))")
        db.execute("CREATE TABLE IF NOT EXISTS revoked (network TEXT, agent TEXT, record TEXT, "
                   "PRIMARY KEY(network,agent))")
        revoked = db.execute("SELECT record FROM revoked WHERE network=? AND agent=?", (network, agent)).fetchone()
        if revoke:
            if revoked:
                return json.loads(revoked[0])
            record = {"body": body, "signature": sign(key, "velveteen-stop-renewal-v1", body)}
            db.execute("INSERT INTO revoked VALUES(?,?,?)", (network, agent, json.dumps(record)))
            return record
        if revoked:
            raise ValueError("membership revoked for renewal")
        prior = db.execute("SELECT proof FROM leases WHERE network=? AND epoch=? AND agent=?",
                           (network, interval, agent)).fetchone()
        if prior:
            return prior[0]
        if "issuance_period_seconds" in policy:
            # One rolling admission budget per issuer and network, independent of how
            # long the current training epoch lasts. Existing grants are idempotent.
            now = time.time()
            db.execute("CREATE TABLE IF NOT EXISTS admissions (network TEXT, issued REAL)")
            db.execute("CREATE INDEX IF NOT EXISTS recent ON admissions(network,issued)")
            db.execute("DELETE FROM admissions WHERE network=? AND issued<=?",
                       (network, now-policy["issuance_period_seconds"]))
            used = db.execute("SELECT COUNT(*) FROM admissions WHERE network=?", (network,)).fetchone()[0]
            if used >= policy["grants_per_issuer"]:
                raise ValueError("issuer rate capacity exhausted")
            db.execute("INSERT INTO admissions VALUES(?,?)", (network, now))
        elif db.execute("SELECT COUNT(*) FROM leases WHERE network=? AND epoch=?",
                        (network, interval)).fetchone()[0] >= policy["grants_per_issuer"]:
            raise ValueError("issuer epoch capacity exhausted")
        proof = sign(key, "velveteen-lease-v1", body)
        db.execute("INSERT INTO leases VALUES(?,?,?,?)", (network, interval, agent, proof))
        return proof


def mailbox(policy, agent, generation):
    return digest(["velveteen-lease-mailbox-v1", statement(policy, agent, generation)])


def fetch(client, policy, agent, generation):
    from .coordination import records, fetch_sharded
    if "prefix_index_v1" in policy:
        return fetch_sharded(client, policy, agent, generation)
    for _, record in records(client, mailbox(policy, agent, generation)):
        try:
            proof = record["lease_v1"]
            verify(policy, agent, generation, proof)
            return proof
        except (ValueError, KeyError, TypeError):
            continue
    return None
