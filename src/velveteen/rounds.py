"""Close a contribution window with one signed inventory from each validator."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from cryptography.exceptions import InvalidSignature

from .checkpoint_sync import _durable_json
from .dataset import canonical_json
from .federation import evaluate_individual
from .generations import _id, signing_record
from .identity import agent_id_from_public_key, load_identity, public_key_bytes, verify_signature
from .peer_transport import _bundle_manifest, _check_holochain_contribution

DOMAIN = b"velveteen-round-inventory-v1\n"
RECONCILE_DOMAIN = b"velveteen-round-reconciliation-v1\n"


def read_inventories(rows, parent, profiles, members, policy, *, phase="inventory"):
    domain = DOMAIN if phase == "inventory" else RECONCILE_DOMAIN
    inventories = {}
    if len(rows) >= 128:
        raise ValueError("round vote index saturated")
    for record in rows:
        try:
            envelope = json.loads(record["envelope_json"])
            body = envelope[phase]
            public = bytes.fromhex(envelope["public_key"])
            signer = agent_id_from_public_key(public)
            if (signer not in members or record["author"] != profiles[signer]["holochain_agent_pubkey"]
                    or body["parent"] != parent or body["policy"] != policy.export()):
                continue
            verify_signature(public, bytes.fromhex(envelope["signature"]), domain + canonical_json(body))
            offers = body["accepted"]
            if (not isinstance(offers, dict) or len(offers) > policy.max_contributors
                    or any(not _id(a) or not _id(c) for a, c in offers.items())
                    or len(set(offers.values())) != len(offers)):
                continue
        except (KeyError, TypeError, ValueError, InvalidSignature):
            continue
        if signer in inventories and inventories[signer] != offers:
            raise ValueError("validator signed conflicting round inventories")
        inventories[signer] = offers
    return inventories


def _check_stop(worker):
    if getattr(worker, "control", None) and worker.control.is_set():
        raise InterruptedError("validator training stopped")


def _reconcile(worker, client, shared, active, profiles, inventories, rows, audit, indexed):
    """Repair a split cutoff using only IDs already named in the two published inventories."""
    policy = worker.policy.rounds
    parent = active["model_id"]
    entries = audit["entries"]
    choices = {}
    for offers in inventories.values():
        for agent, cid in offers.items():
            choices.setdefault(agent, set()).add(cid)
    eligible = {agent: next(iter(ids)) for agent, ids in choices.items() if len(ids) == 1}
    known = read_inventories(rows, parent, profiles, worker.members, policy, phase="reconciliation")
    envelope = signing_record(worker.identity, parent, "reconciliation")
    if envelope is None and worker.agent not in known:
        accepted = {}
        pending = set()
        for agent, cid in sorted(eligible.items()):
            _check_stop(worker)
            # A second inconsistent announcement excludes that author's update on this signer.
            if set(indexed.get(agent, {})) - {cid}:
                continue
            key = cid if cid not in entries or entries[cid]["agent"] == agent else agent + "/" + cid
            result = entries.setdefault(key, {"agent": agent, "contribution_id": cid,
                                               "status": "excluded", "reason": "not available at local round close"})
            if result.get("status") == "rejected":
                continue
            record = indexed.get(agent, {}).get(cid)
            bundle = shared / cid[7:]
            if not record or not bundle.is_dir():
                pending.add(agent)
                result.update(status="excluded", reason=worker.transfer_errors.get(
                    cid, "signed announcement or artifact unavailable during reconciliation"))
                continue
            try:
                manifest = _bundle_manifest(bundle, verify_delta=False)
                _check_holochain_contribution(record, manifest, profiles[agent])
                if getattr(worker.policy, "education", None):
                    from .education import verify_assignment
                    verify_assignment(worker.policy.education, active, manifest)
                created = datetime.fromisoformat(manifest["created_utc"])
                if created.tzinfo is None or not -300 <= time.time() - created.timestamp() <= policy.max_age_seconds:
                    raise ValueError("signed contribution timestamp outside the allowed window")
                if not result.get("losses"):
                    result["losses"] = evaluate_individual(Path(active["run"]), bundle, parent, worker.evaluation,
                                                           agent, cid, policy.max_update_norm, policy.min_improvement)
                result.update(status="accepted", created=created.timestamp())
                result.pop("reason", None)
                accepted[agent] = cid
            except (ValueError, KeyError, TypeError, OverflowError, OSError, InvalidSignature) as exc:
                result.update(status="rejected", reason=str(exc)[:240])
        if len(accepted) >= 2:
            audit.setdefault("reconciliation_ready", time.time())
        grace = min(policy.max_age_seconds, max(180, 2 * policy.collection_seconds))
        if (len(accepted) < 2 or pending
                and time.time() < audit.get("reconciliation_ready", time.time()) + grace):
            worker._status("reconciling_inventories", contributions=len(accepted), entries=entries)
            return None
        order = sorted(accepted, key=lambda a: (a not in worker.members, a))
        body = {"parent": parent, "policy": policy.export(),
                "accepted": {a: accepted[a] for a in order[:policy.max_contributors]}}
        key = load_identity(worker.identity)
        envelope = signing_record(worker.identity, parent, "reconciliation", {
            "reconciliation": body, "public_key": public_key_bytes(key).hex(),
            "signature": key.sign(RECONCILE_DOMAIN + canonical_json(body)).hex()})
    if envelope and worker.agent not in known:
        _check_stop(worker)
        client.call("publish-generation-vote", vote={"parent_model_id": parent,
                    "envelope_json": canonical_json(envelope).decode()})
        known[worker.agent] = envelope["reconciliation"]["accepted"]
    if set(known) != worker.members:
        worker._status("waiting_for_reconciliation", entries=entries)
        return None
    left, right = known.values()
    return {agent: cid for agent, cid in sorted(left.items())
            if eligible.get(agent) == cid and right.get(agent) == cid}


def select_round(worker, client, shared: Path, root: Path, active, profiles):
    """Only entries independently accepted by both signers can enter a candidate."""
    policy = worker.policy.rounds
    parent = active["model_id"]
    ballot = root / "inventory.json"
    recorded = signing_record(worker.identity, parent, "inventory")
    if recorded is not None and not ballot.exists():
        _durable_json(ballot, recorded)
    journal = root / "evaluations.json"
    audit = json.loads(journal.read_text()) if journal.exists() else {"opened": time.time(), "entries": {}}
    entries = audit["entries"]
    records = client.list_contributions(parent)
    indexed = {}
    for row in records:
        entry = row["contribution"]
        agent, cid = entry["agent_id"], entry["contribution_id"]
        if not _id(cid) or not _id(agent):
            continue
        if agent not in profiles or row["holochain_agent_pubkey"] != profiles[agent]["holochain_agent_pubkey"]:
            continue
        indexed.setdefault(agent, {})[cid] = row
    def entry_for(agent, cid, **initial):
        # A registered identity can claim another author's content ID in DHT metadata.
        # Its rejected claim must not overwrite the actual author's evaluation.
        key = cid if cid not in entries or entries[cid]["agent"] == agent else agent + "/" + cid
        return entries.setdefault(key, {"agent": agent, "contribution_id": cid, **initial})

    seen = {}
    for key, entry in entries.items():
        seen.setdefault(entry["agent"], set()).add(entry.get("contribution_id", key))
    for agent, updates in indexed.items():
        seen.setdefault(agent, set()).update(updates)
    if not ballot.exists():
        for agent, updates in sorted(indexed.items()):
            for cid, record in sorted(updates.items()):
                _check_stop(worker)
                result = entry_for(agent, cid, status="awaiting_evaluation")
                if len(seen[agent]) > 1:
                    result.update(status="rejected", reason="multiple distinct updates from this identity for one parent")
                    continue
                if result["status"] in {"accepted", "rejected"}:
                    continue
                path = shared / cid[7:]
                if not path.is_dir():
                    if cid in worker.transfer_errors:
                        result["reason"] = worker.transfer_errors[cid]
                    continue
                try:
                    manifest = _bundle_manifest(path, verify_delta=False)
                    _check_holochain_contribution(record, manifest, profiles[agent])
                    if getattr(worker.policy, "education", None):
                        from .education import verify_assignment
                        verify_assignment(worker.policy.education, active, manifest)
                    created = datetime.fromisoformat(manifest["created_utc"])
                    if created.tzinfo is None or not -300 <= time.time() - created.timestamp() <= policy.max_age_seconds:
                        raise ValueError("signed contribution timestamp outside the allowed window")
                    losses = evaluate_individual(Path(active["run"]), path, parent, worker.evaluation,
                                                 agent, cid, policy.max_update_norm, policy.min_improvement)
                    result.pop("reason", None)
                    result.update(status="accepted", losses=losses, created=created.timestamp())
                except (ValueError, KeyError, TypeError, OverflowError, OSError, InvalidSignature) as exc:
                    result.update(status="rejected", reason=str(exc)[:240])
        for entry in entries.values():
            if len(seen[entry["agent"]]) > 1:
                entry.update(status="rejected", reason="multiple distinct updates from this identity for one parent")
        _durable_json(journal, audit)
    rows = client.call("list-generation-votes", parent_model_id=parent)
    known = read_inventories(rows, parent, profiles, worker.members, policy)
    if not ballot.exists() and worker.agent not in known:
        for entry in entries.values():
            if entry["status"] == "accepted" and time.time() - entry.get("created", audit["opened"]) > policy.max_age_seconds:
                entry.update(status="rejected", reason="contribution expired before the round closed")
        accepted = {entry["agent"]: entry.get("contribution_id", key) for key, entry in entries.items()
                    if entry["status"] == "accepted" and entry["agent"] in profiles}
        # Open the collection period after a viable set is available. This gives
        # peers a full interval even when bootstrap or weight transfer was slow.
        if len(accepted) >= 2 and "ready" not in audit:
            audit["ready"] = time.time()
            _durable_json(journal, audit)
        # Allow one additional, bounded transfer interval for announced bundles.
        # An offline author cannot hold an otherwise viable round indefinitely.
        waiting_for_files = any(row["status"] == "awaiting_evaluation" for row in entries.values())
        grace = min(180, policy.collection_seconds)
        if policy.reconcile_partial:
            grace = min(360, max(180, 2 * policy.collection_seconds))
        delay = policy.collection_seconds + (grace if waiting_for_files else 0)
        if len(accepted) < 2 or time.time() < audit.get("ready", time.time()) + delay:
            _durable_json(journal, audit)
            worker._status("collecting", contributions=len(entries), entries=entries)
            return None
        # One equal-weight update per identity. Prefer the pilot validators in
        # a full round, then order external identities by their public ID.
        order = sorted(accepted, key=lambda a: (a not in worker.members, a))
        offers = {agent: accepted[agent] for agent in order[:policy.max_contributors]}
        for agent in order[policy.max_contributors:]:
            entry_for(agent, accepted[agent]).update(status="excluded", reason="round contributor limit")
        body = {"parent": parent, "policy": policy.export(), "accepted": offers}
        key = load_identity(worker.identity)
        envelope = {"inventory": body, "public_key": public_key_bytes(key).hex(),
                    "signature": key.sign(DOMAIN + canonical_json(body)).hex()}
        _durable_json(ballot, signing_record(worker.identity, parent, "inventory", envelope))
    if ballot.exists():
        envelope = json.loads(ballot.read_text())
        if worker.agent in known and known[worker.agent] != envelope["inventory"]["accepted"]:
            raise ValueError("saved inventory conflicts with published inventory")
        if worker.agent not in known:
            _check_stop(worker)
            client.call("publish-generation-vote", vote={"parent_model_id": parent,
                        "envelope_json": canonical_json(envelope).decode()})
        known[worker.agent] = envelope["inventory"]["accepted"]
    for agent, updates in indexed.items():
        for cid in updates:
            entry_for(agent, cid, status="excluded", reason="arrived after local round close")
    for result in entries.values():
        if result["status"] == "awaiting_evaluation":
            result.update(status="excluded", reason=result.get("reason", "artifact unavailable at local round close"))
    if set(known) != worker.members:
        _durable_json(journal, audit)
        worker._status("waiting_for_inventory", contributions=len(entries), entries=entries)
        return None
    left, right = known.values()
    selected = {agent: cid for agent, cid in sorted(left.items()) if right.get(agent) == cid}
    if len(selected) < 2 or (policy.reconcile_partial and left != right):
        selected = _reconcile(worker, client, shared, active, profiles, known, rows, audit, indexed)
        if selected is None:
            _durable_json(journal, audit)
            return None
    for cid, result in entries.items():
        if result["status"] == "accepted" and selected.get(result["agent"]) != result.get("contribution_id", cid):
            result.update(status="excluded", reason="outside the intersection of signed validator inventories")
    _durable_json(journal, audit)
    worker._status("evaluating_candidate" if len(selected) >= 2 else "round_blocked",
                   entries=entries, contributions=len(selected))
    return selected if len(selected) >= 2 else None
