"""Verify approved lineage independently of checkpoint availability."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature

from .dataset import canonical_json, sha256_bytes
from .generations import MODEL_ID_VERSION, _id, verify_approval_signature, verify_approvals

MAX_GENERATIONS = 256
DYNAMIC_POLICY = "registered-contributors-unanimous-v1"
MAX_ROUND_MEMBERS = 8


@dataclass(frozen=True)
class RoundPolicy:
    max_contributors: int = 8
    min_improvement: float = 1e-6
    max_update_norm: float = 10.0
    collection_seconds: int = 120
    max_age_seconds: int = 86400
    reconcile_partial: bool = True

    def __post_init__(self):
        if (type(self.reconcile_partial) is not bool
                or type(self.max_contributors) is not int or not 2 <= self.max_contributors <= MAX_ROUND_MEMBERS
                or type(self.collection_seconds) is not int or not 15 <= self.collection_seconds <= 86400
                or type(self.max_age_seconds) is not int or not self.collection_seconds <= self.max_age_seconds <= 604800
                or any(type(x) not in (int, float) or not math.isfinite(x)
                       for x in (self.min_improvement, self.max_update_norm))
                or self.min_improvement < 1e-6 or self.max_update_norm <= 0):
            raise ValueError("invalid dynamic contribution policy limits")

    def export(self):
        settings = vars(self).copy()
        if not self.reconcile_partial:
            # Existing signed policies must round-trip byte for byte.
            del settings["reconcile_partial"]
        return settings


IDENTITY_FIELDS = ("version", "architecture", "tokenizer_id", "weight_hash", "parent_model_id")


def _model_id(record: dict[str, Any]) -> str:
    return "sha256:" + sha256_bytes(canonical_json({key: record[key] for key in IDENTITY_FIELDS}))


@dataclass(frozen=True)
class SyncPolicy:
    seed: dict[str, Any]
    members: frozenset[str]
    evaluation_datasets: tuple[str, ...]

    rounds: RoundPolicy | None = None
    education: dict | None = None

    @classmethod
    def from_registry(cls, state: dict[str, Any]) -> SyncPolicy:
        seed = state["seed"]
        education = state.get("education_policy")
        schema = 4 if education and "legacy" in education else 3 if education else 2 if "round_policy" in state else 1
        return cls.parse({
            "schema": schema,
            **({"education_policy": state["education_policy"]} if "education_policy" in state else {}),
            **({"round_policy": state["round_policy"]} if "round_policy" in state else {}),
            "seed": {key: seed[key] for key in (*IDENTITY_FIELDS, "model_id", "generation")},
            "members": state["members"],
            "evaluation_dataset_ids": state["evaluation_dataset_ids"],
        })

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> SyncPolicy:
        seed = raw["seed"]
        members = raw["members"]
        datasets = raw["evaluation_dataset_ids"]
        if (type(raw.get("schema")) is not int or raw["schema"] not in (1, 2, 3, 4) or (raw["schema"] >= 3) != ("education_policy" in raw)
                or (raw["schema"] >= 2) != ("round_policy" in raw) or seed["version"] != MODEL_ID_VERSION or seed["generation"] != 0
                or seed["parent_model_id"] is not None or not isinstance(seed["architecture"], dict)
                or not _id(seed["tokenizer_id"]) or not _id(seed["weight_hash"]) or seed["model_id"] != _model_id(seed)
                or not isinstance(members, list) or len(members) != 2 or not all(_id(x) for x in members)
                or len(set(members)) != 2 or not isinstance(datasets, list) or not 1 <= len(datasets) <= 8
                or not all(_id(x) for x in datasets) or len(set(datasets)) != len(datasets)):
            raise ValueError("invalid pinned synchronization policy")
        rounds = None
        if raw["schema"] >= 2:
            settings = raw["round_policy"]
            if not isinstance(settings, dict):
                raise ValueError("incomplete round policy")
            if set(settings) == set(RoundPolicy(reconcile_partial=False).export()):
                rounds = RoundPolicy(**settings, reconcile_partial=False)
            elif set(settings) == set(RoundPolicy().export()) and settings["reconcile_partial"] is True:
                rounds = RoundPolicy(**settings)
            else:
                raise ValueError("incomplete round policy")
            if (rounds.max_contributors + 1) * len(datasets) > 48:
                raise ValueError("round evidence would exceed the Holochain approval envelope")
        education = raw.get("education_policy")
        if raw["schema"] == 4:
            from .enrollment import verify_policy
            verify_policy(raw)
        if raw["schema"] == 3:
            from .education import check_policy
            check_policy(education, members, datasets)
            if (rounds.max_contributors + 1) * len(datasets) > 40:
                raise ValueError("education evidence exceeds the approval budget")
        return cls(seed, frozenset(members), tuple(datasets), rounds, education)

    @classmethod
    def read(cls, path: Path) -> SyncPolicy:
        with path.open("rb") as stream:
            raw = stream.read(32_769)
        if len(raw) > 32_768:
            raise ValueError("synchronization policy exceeds 32 KiB")
        return cls.parse(json.loads(raw))

    def export(self) -> dict[str, Any]:
        return {"schema": 4 if self.education and "legacy" in self.education else 3 if self.education else 2 if self.rounds else 1,
                **({"education_policy": self.education} if self.education else {}),
                **({"round_policy": self.rounds.export()} if self.rounds else {}), "seed": self.seed, "members": sorted(self.members),
                "evaluation_dataset_ids": list(self.evaluation_datasets)}

    def check_manifest(self, manifest: dict[str, Any], parent: dict[str, Any]) -> None:
        if self.education:
            from .education import verify_progress
            from .enrollment import current
            verify_progress(current(self.education, parent), parent, manifest)
            if ("legacy" in self.education and manifest["generation"] == self.education["generation"]
                    and manifest["model_id"] != self.education["anchor"]):
                raise ValueError("signed transition anchor differs from history")
        elif "education" in manifest:
            raise ValueError("educational evidence requires a pinned education policy")
        contributors = manifest["contributors"]
        if (manifest["version"] != MODEL_ID_VERSION or manifest["policy"] != (DYNAMIC_POLICY if self.rounds else "unanimous-pilot-v1")
                or type(manifest["generation"]) is not int or manifest["generation"] != parent["generation"] + 1
                or manifest["parent_model_id"] != parent["model_id"]
                or manifest["architecture"] != self.seed["architecture"]
                or manifest["tokenizer_id"] != self.seed["tokenizer_id"]
                or not _id(manifest["weight_hash"]) or manifest["model_id"] != _model_id(manifest)
                or manifest["evaluation_dataset_ids"] != list(self.evaluation_datasets)
                or manifest["aggregation"] != "uniform-mean-model-delta-v1"
                or not isinstance(contributors, list)
                or not 2 <= len(contributors) <= (self.rounds.max_contributors if self.rounds else 2)
                or not all(_id(row["agent_id"]) for row in contributors)
                or len({row["agent_id"] for row in contributors}) != len(contributors)
                or (not self.rounds and {row["agent_id"] for row in contributors} != self.members)
                or (self.rounds and (manifest.get("round_policy") != self.rounds.export()
                    or contributors != sorted(contributors, key=lambda row: row["agent_id"])))
                or any(not _id(row["contribution_id"]) for row in contributors)
                or len({row["contribution_id"] for row in contributors}) != len(contributors)):
            raise ValueError("generation violates the pinned lineage or membership policy")

    def verify_chain(self, chain: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.rounds and len(chain) > MAX_GENERATIONS:
            raise ValueError("generation history exceeds the supported depth")
        parent = self.seed
        for record in chain:
            manifest = record["manifest"]
            self.check_manifest(manifest, parent)
            verify_approvals(manifest, record["approvals"], set(self.members))
            parent = manifest
        return parent

    def discover(self, client: Any, known: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.verify_chain(known)
        return self._walk(client, self.seed, known, None if self.rounds else MAX_GENERATIONS)

    def discover_from(self, client, verified_parent):
        """Check for a newer certificate immediately before a local publication."""
        return self._walk(client, verified_parent, [], None if self.rounds else MAX_GENERATIONS)

    def _walk(self, client, parent, known, limit, *, audit=False):
        history = []
        page = {}
        while limit is None or len(history) <= limit:
            depth = len(history)
            if audit and depth == len(known):
                return history
            votes: dict[bytes, tuple[dict[str, Any], dict[str, Any]]] = {}
            parent_id = parent["model_id"]
            if self.rounds and hasattr(client, "generation_page"):
                if parent_id not in page:
                    ids = [parent_id] + [e["manifest"]["model_id"] for e in known[depth:depth+11]]
                    page = client.generation_page(ids, follow=len(ids) == 1)
                rows = page.pop(parent_id)
            else:
                rows = client.call("list-generation-votes", parent_model_id=parent_id)
            if not isinstance(rows, list) or len(rows) >= 128:
                raise ValueError("generation vote index is saturated or malformed; complete conflict checks are unavailable")
            for row in rows:
                try:
                    vote = json.loads(row["envelope_json"])
                    manifest, approval = vote["manifest"], vote["approval"]
                    self.check_manifest(manifest, parent)
                    signer = verify_approval_signature(manifest, approval)
                    if signer not in self.members:
                        continue
                    _, signatures = votes.setdefault(canonical_json(manifest), (manifest, {}))
                    signed = signatures.setdefault(signer, {})
                    signed[approval["signature"]] = approval
                except (KeyError, TypeError, ValueError, InvalidSignature):
                    continue
            certified = {}
            if depth < len(known):
                record = known[depth]
                certified[canonical_json(record["manifest"])] = record
            for key, (manifest, signatures) in votes.items():
                if set(signatures) != self.members:
                    continue
                first, second = sorted(signatures)
                for approval in signatures[first].values():
                    for counterpart in signatures[second].values():
                        try:
                            verify_approvals(manifest, [approval, counterpart], set(self.members))
                        except (KeyError, TypeError, ValueError, InvalidSignature):
                            continue
                        certified.setdefault(key, {"manifest": manifest, "approvals": [approval, counterpart]})
                        break
                    if key in certified:
                        break
            if len(certified) > 1:
                raise ValueError(f"conflicting unanimous approvals for parent {parent['model_id']}")
            if not certified:
                return history
            record = next(iter(certified.values()))
            history.append(record)
            parent = record["manifest"]
        raise ValueError("generation history exceeds the supported depth")


class LineagePoll:
    """Reuse only an in-process verified prefix. No persisted hint establishes trust."""

    def __init__(self, policy):
        self.policy = policy
        self.fingerprint = None
        self.offset = 0

    @staticmethod
    def fingerprint_of(chain):
        import hashlib
        state = hashlib.sha256()
        for row in chain:
            state.update(canonical_json(row) + b"\n")
        return state.digest()

    def discover(self, client, known):
        if not self.policy.education or "legacy" not in self.policy.education or len(known) < 24:
            return self.policy.discover(client, known)
        if self.fingerprint != self.fingerprint_of(known):
            history = self.policy.discover(client, known)
            self.offset = 0
        else:
            # Always check the latest 12 parents. Cycle over earlier certificates in
            # 12-entry pages, without trusting the bridge to validate their votes.
            boundary = len(known) - 12
            start = self.offset % boundary
            segment = known[start:min(boundary, start+12)]
            base = known[start-1]["manifest"] if start else self.policy.seed
            self.policy._walk(client, base, segment, None, audit=True)
            tip = known[boundary-1]["manifest"]
            suffix = self.policy._walk(client, tip, known[boundary:], None)
            history = known[:boundary] + suffix
            self.offset = (start + len(segment)) % boundary
        self.fingerprint = self.fingerprint_of(history)
        return history
