"""Verify approved lineage independently of checkpoint availability."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature

from .dataset import canonical_json, sha256_bytes
from .generations import MODEL_ID_VERSION, _id, verify_approval_signature, verify_approvals

MAX_GENERATIONS = 256
IDENTITY_FIELDS = ("version", "architecture", "tokenizer_id", "weight_hash", "parent_model_id")


def _model_id(record: dict[str, Any]) -> str:
    return "sha256:" + sha256_bytes(canonical_json({key: record[key] for key in IDENTITY_FIELDS}))


@dataclass(frozen=True)
class SyncPolicy:
    seed: dict[str, Any]
    members: frozenset[str]
    evaluation_datasets: tuple[str, ...]

    @classmethod
    def from_registry(cls, state: dict[str, Any]) -> SyncPolicy:
        seed = state["seed"]
        return cls.parse({
            "schema": 1,
            "seed": {key: seed[key] for key in (*IDENTITY_FIELDS, "model_id", "generation")},
            "members": state["members"],
            "evaluation_dataset_ids": state["evaluation_dataset_ids"],
        })

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> SyncPolicy:
        seed = raw["seed"]
        members = raw["members"]
        datasets = raw["evaluation_dataset_ids"]
        if (raw.get("schema") != 1 or seed["version"] != MODEL_ID_VERSION or seed["generation"] != 0
                or seed["parent_model_id"] is not None or not isinstance(seed["architecture"], dict)
                or not _id(seed["tokenizer_id"]) or not _id(seed["weight_hash"]) or seed["model_id"] != _model_id(seed)
                or not isinstance(members, list) or len(members) != 2 or not all(_id(x) for x in members)
                or len(set(members)) != 2 or not isinstance(datasets, list) or not 1 <= len(datasets) <= 8
                or not all(_id(x) for x in datasets) or len(set(datasets)) != len(datasets)):
            raise ValueError("invalid pinned synchronization policy")
        return cls(seed, frozenset(members), tuple(datasets))

    @classmethod
    def read(cls, path: Path) -> SyncPolicy:
        with path.open("rb") as stream:
            raw = stream.read(32_769)
        if len(raw) > 32_768:
            raise ValueError("synchronization policy exceeds 32 KiB")
        return cls.parse(json.loads(raw))

    def export(self) -> dict[str, Any]:
        return {"schema": 1, "seed": self.seed, "members": sorted(self.members),
                "evaluation_dataset_ids": list(self.evaluation_datasets)}

    def check_manifest(self, manifest: dict[str, Any], parent: dict[str, Any]) -> None:
        contributors = manifest["contributors"]
        if (manifest["version"] != MODEL_ID_VERSION or manifest["policy"] != "unanimous-pilot-v1"
                or type(manifest["generation"]) is not int or manifest["generation"] != parent["generation"] + 1
                or manifest["parent_model_id"] != parent["model_id"]
                or manifest["architecture"] != self.seed["architecture"]
                or manifest["tokenizer_id"] != self.seed["tokenizer_id"]
                or not _id(manifest["weight_hash"]) or manifest["model_id"] != _model_id(manifest)
                or manifest["evaluation_dataset_ids"] != list(self.evaluation_datasets)
                or manifest["aggregation"] != "uniform-mean-model-delta-v1"
                or len(contributors) != 2 or {row["agent_id"] for row in contributors} != self.members
                or any(not _id(row["contribution_id"]) for row in contributors)
                or len({row["contribution_id"] for row in contributors}) != 2):
            raise ValueError("generation violates the pinned lineage or membership policy")

    def verify_chain(self, chain: list[dict[str, Any]]) -> dict[str, Any]:
        if len(chain) > MAX_GENERATIONS:
            raise ValueError("generation history exceeds the supported depth")
        parent = self.seed
        for record in chain:
            manifest = record["manifest"]
            self.check_manifest(manifest, parent)
            verify_approvals(manifest, record["approvals"], set(self.members))
            parent = manifest
        return parent

    def discover(self, client: Any, known: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Check each known edge for conflicting certificates too. DHT omissions cannot
        # replace a previously verified child or roll the local participant backwards.
        self.verify_chain(known)
        history = []
        parent = self.seed
        for depth in range(MAX_GENERATIONS + 1):
            votes: dict[bytes, tuple[dict[str, Any], dict[str, Any]]] = {}
            rows = client.call("list-generation-votes", parent_model_id=parent["model_id"])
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
