"""Versioned model identities and local activation records for the two-node pilot."""
from __future__ import annotations

import fcntl
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch

from .checkpoint import load_checkpoint, read_checkpoint_metadata
from .config import ModelConfig
from .dataset import canonical_json, sha256_bytes
from .identity import agent_id_from_public_key, load_identity, public_key_bytes, verify_signature
from .model import VelveteenLM
from .tokenizer import ByteBPETokenizer

MODEL_ID_VERSION = 1
APPROVAL_DOMAIN = b"velveteen-model-approval-v1\n"


def _id(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 71 and value.startswith("sha256:") and all(
        char in "0123456789abcdef" for char in value[7:]
    )


def signing_record(identity: Path, parent: str, kind: str, value=None, *, endorsements=()):
    """Keep immutable choices beside the enrolled key across model-cache rebuilds."""
    from .checkpoint_sync import _durable_json, _sync_directory
    if not _id(parent) or kind not in {
        "inventory", "reconciliation", "approval", "submission", "transition", "review", "authority", "committee"
    }:
        raise ValueError("invalid signing journal record")
    directory = identity.resolve().with_name(identity.resolve().name + ".round-journal")
    directory.mkdir(exist_ok=True, mode=0o700)
    _sync_directory(directory.parent)
    # A schema 5 delegation spends the original validator's successor decision.
    # Reserve the *same* slot as a legacy approval so even older software sees
    # an incompatible decision. Its signature has a distinct signing domain.
    phase = "approval" if kind == "authority" else kind
    record = directory / (parent[7:] + "." + phase + ".json")
    with (directory / "journal.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if value is not None and kind in {"transition", "authority"} and not record.exists():
            if any((directory / (parent[7:] + "." + other + ".json")).exists()
                   for other in ("approval", "inventory", "submission", "reconciliation")):
                raise ValueError("transition requires an untouched round boundary")
        if value is not None and phase == "approval":
            change = directory / (parent[7:] + ".transition.json")
            if change.exists() and json.loads(change.read_text()) not in endorsements:
                raise ValueError("approval conflicts with the journaled policy transition")
        if record.exists():
            existing = json.loads(record.read_text())
            if value is not None and value != existing:
                raise ValueError(f"validator already recorded a different {kind} for this parent")
            return existing
        if value is not None:
            _durable_json(record, value)
        return value


def model_identity(run: Path, parent: str | None = None) -> dict[str, Any]:
    """Verify local artifacts and hash canonical weights separately from runtime metadata."""
    if parent is not None and not _id(parent):
        raise ValueError("invalid parent network model ID")
    if sys.byteorder != "little":
        raise ValueError("network model identity v1 requires a little-endian host")
    _, metadata = read_checkpoint_metadata(run)
    config = ModelConfig.from_dict(metadata["model_config"])
    tokenizer = ByteBPETokenizer.load(run / "tokenizer.json")
    with torch.random.fork_rng(devices=[]):
        model = VelveteenLM(config)
        load_checkpoint(run, model, expected_tokenizer_id=tokenizer.tokenizer_id)
    tensors = []
    for name, value in sorted(model.state_dict().items()):
        raw = bytes(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
        tensors.append({
            "name": name, "dtype": str(value.dtype), "shape": list(value.shape), "sha256": sha256_bytes(raw),
        })
    content = {
        "version": MODEL_ID_VERSION,
        "architecture": config.to_dict(),
        "tokenizer_id": tokenizer.tokenizer_id,
        "weight_hash": "sha256:" + sha256_bytes(canonical_json(tensors)),
        "parent_model_id": parent,
    }
    return {
        **content,
        "model_id": "sha256:" + sha256_bytes(canonical_json(content)),
        "checkpoint_id": metadata["checkpoint_id"],
    }


def sign_approval(manifest: dict[str, Any], identity: Path, losses: list[dict[str, Any]],
                  individual: dict | None = None) -> dict[str, Any]:
    key = load_identity(identity)
    public = public_key_bytes(key)
    statement = {"manifest": manifest, "losses": losses}
    if individual is not None:
        statement["individual"] = individual
    return {
        **({"individual": individual} if individual is not None else {}),
        "public_key": public.hex(), "losses": losses,
        "signature": key.sign(APPROVAL_DOMAIN + canonical_json(statement)).hex(),
    }


def verify_approval_signature(manifest: dict[str, Any], approval: dict[str, Any]) -> str:
    public = bytes.fromhex(approval["public_key"])
    signer = agent_id_from_public_key(public)
    statement = {"manifest": manifest, "losses": approval["losses"]}
    if "individual" in approval:
        statement["individual"] = approval["individual"]
    verify_signature(public, bytes.fromhex(approval["signature"]), APPROVAL_DOMAIN + canonical_json(statement))
    return signer


def verify_approvals(
    manifest: dict[str, Any], approvals: list[dict[str, Any]], members: set[str],
) -> None:
    """Require unanimous pilot signatures over one manifest and each signer's evidence."""
    if len(members) != 2 or not all(_id(member) for member in members):
        raise ValueError("pilot policy requires two trusted validator IDs")
    if len(approvals) != 2:
        raise ValueError("both trusted validators must approve")
    approved = set()
    for approval in approvals:
        agent = verify_approval_signature(manifest, approval)
        if agent not in members or agent in approved:
            raise ValueError("unknown or duplicate validator")
        expected = manifest["evaluation_dataset_ids"]
        minimum = manifest.get("round_policy", {}).get("min_improvement", 1e-6)
        evidence = [approval["losses"]]
        if "round_policy" in manifest:
            ids = {row["contribution_id"] for row in manifest["contributors"]}
            if set(approval.get("individual", {})) != ids:
                raise ValueError("missing independent contribution evaluations")
            evidence.extend(approval["individual"].values())
        for losses in evidence:
            if not expected or len(losses) != len(expected):
                raise ValueError("missing evaluation results")
            for index, (loss, dataset) in enumerate(zip(losses, expected, strict=True)):
                before, after = loss["parent_loss"], loss["candidate_loss"]
                if loss["dataset_id"] != dataset or not all(
                    type(value) in (float, int) and math.isfinite(value) and value >= 0
                    for value in (before, after)
                ):
                    raise ValueError("invalid evaluation evidence")
                if before - after < (minimum if index == 0 else 0):
                    raise ValueError("candidate failed the improvement or historical regression gate")
        approved.add(agent)


class ActiveModelRegistry:
    """Serialize activation and rollback while retaining immutable checkpoint paths."""

    def __init__(self, path: Path):
        self.path = path
        self.lock_path = path.with_suffix(path.suffix + ".lock")

    def read(self) -> dict[str, Any]:
        state = json.loads(self.path.read_text(encoding="utf-8"))
        if state.get("version") != 1:
            raise ValueError("unsupported active model registry version")
        return state

    def _write(self, state: dict[str, Any]) -> None:
        fd, name = tempfile.mkstemp(prefix=".active-model-", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(canonical_json(state) + b"\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            Path(name).unlink(missing_ok=True)

    def initialize(self, seed_run: Path, members: set[str], evaluation_dataset_ids: list[str], *, round_policy=None, education_policy=None) -> dict[str, Any]:
        if len(members) != 2 or not all(_id(member) for member in members):
            raise ValueError("pilot policy requires two trusted validator IDs")
        if not evaluation_dataset_ids or len(set(evaluation_dataset_ids)) != len(evaluation_dataset_ids) or not all(
            _id(dataset) for dataset in evaluation_dataset_ids
        ):
            raise ValueError("configure distinct evaluation dataset IDs")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.path.exists():
                raise FileExistsError("active registry already exists")
            seed = {**model_identity(seed_run), "run": str(seed_run.resolve()), "generation": 0}
            if education_policy and not ByteBPETokenizer.load(seed_run / "tokenizer.json").chat_format:
                raise ValueError("education requires a chat tokenizer")
            state = {
                **({"education_policy": education_policy} if education_policy else {}),
                **({"round_policy": round_policy.export()} if round_policy else {}),
                "version": 1, "members": sorted(members), "evaluation_dataset_ids": evaluation_dataset_ids,
                "seed": seed, "active": seed, "previous": None, "history": [],
            }
            from .synchronization import SyncPolicy
            SyncPolicy.from_registry(state)
            self._write(state)
            return state

    def evaluate_and_sign(self, run: Path, identity_path: Path, datasets: list[Path], contributions: list[Path], *, network_parent_id: str | None = None,
                          selected: dict[str, str] | None = None) -> dict[str, Any]:
        from .dataset import load_prepared_dataset
        from .federation import _validation_loss, aggregate_contributions, evaluate_individual
        from .synchronization import DYNAMIC_POLICY, SyncPolicy

        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.read()
            active = state["active"]
            if network_parent_id is not None and network_parent_id != active["model_id"]:
                raise ValueError("contributions are for a stale network parent")
            signer = agent_id_from_public_key(public_key_bytes(load_identity(identity_path)))
            if signer not in state["members"]:
                raise ValueError("the local signing identity is not a trusted validator")
            candidate = model_identity(run, active["model_id"])
            _, metadata = read_checkpoint_metadata(run)
            round_manifest = json.loads((run / "round_manifest.json").read_text(encoding="utf-8"))
            contributors = round_manifest["contributors"]
            policy = SyncPolicy.from_registry(state)
            individual = None
            if policy.rounds:
                if (selected is None or not 2 <= len(selected) <= policy.rounds.max_contributors
                        or len(contributors) != len(selected)
                        or {row["agent_id"]: row["contribution_id"] for row in contributors} != selected):
                    raise ValueError("candidate differs from the agreed round selection")
                individual = {}
                for bundle in contributions:
                    contribution = json.loads((bundle / "manifest.json").read_text())
                    agent = contribution["agent_id"]
                    cid = selected[agent]
                    individual[cid] = evaluate_individual(Path(active["run"]), bundle, active["model_id"],
                                                          datasets, agent, cid, policy.rounds.max_update_norm,
                                                          policy.rounds.min_improvement)
            elif len(contributors) != 2 or {row["agent_id"] for row in contributors} != set(state["members"]):
                raise ValueError("candidate round must contain both trusted contributors")
            if (
                metadata["parent_checkpoint_ids"] != [active["checkpoint_id"]]
                or candidate["architecture"] != active["architecture"]
                or candidate["tokenizer_id"] != active["tokenizer_id"]
                or round_manifest["checkpoint_id"] != candidate["checkpoint_id"]
                or round_manifest["method"] != "uniform-mean-model-delta-v1"
            ):
                raise ValueError("candidate checkpoint or round metadata has incompatible lineage")
            prepared = [load_prepared_dataset(path) for path in datasets]
            if [item.manifest["dataset_id"] for item in prepared] != state["evaluation_dataset_ids"]:
                raise ValueError("evaluation dataset IDs differ from the registry policy")
            if {row["dataset_id"] for row in contributors} & set(state["evaluation_dataset_ids"]):
                raise ValueError("evaluation must use datasets separate from contribution training")
            with tempfile.TemporaryDirectory(prefix="velveteen-verify-round-") as directory:
                rebuilt = Path(directory) / "candidate"
                aggregate_contributions(
                    base_run=Path(active["run"]), contribution_dirs=contributions,
                    trusted_agent_ids=set(selected) if policy.rounds else set(state["members"]), evaluation_dataset_dir=datasets[0],
                    max_update_norm=policy.rounds.max_update_norm if policy.rounds else 10.0,
                    output_dir=rebuilt, max_regression=0, network_parent_id=network_parent_id,
                )
                rebuilt_manifest = json.loads((rebuilt / "round_manifest.json").read_text(encoding="utf-8"))
                if (model_identity(rebuilt, active["model_id"])["model_id"] != candidate["model_id"]
                        or rebuilt_manifest["contributors"] != contributors):
                    raise ValueError("candidate weights or provenance differ from the locally verified aggregation")
            config = ModelConfig.from_dict(candidate["architecture"])
            tokenizer = ByteBPETokenizer.load(run / "tokenizer.json")
            with torch.random.fork_rng(devices=[]):
                parent_model = VelveteenLM(config)
                load_checkpoint(active["run"], parent_model, expected_tokenizer_id=tokenizer.tokenizer_id)
                model = VelveteenLM(config)
                load_checkpoint(run, model, expected_tokenizer_id=tokenizer.tokenizer_id)
            losses = []
            for index, dataset in enumerate(prepared):
                before = _validation_loss(parent_model, dataset, tokenizer)
                after = _validation_loss(model, dataset, tokenizer)
                if (index == 0 and before - after < (policy.rounds.min_improvement if policy.rounds else 1e-6)) or (index > 0 and after > before):
                    raise ValueError(f"evaluation dataset {index + 1} rejected the candidate: {before:.6f} -> {after:.6f}")
                losses.append({"dataset_id": dataset.manifest["dataset_id"],
                               "parent_loss": before, "candidate_loss": after})
            manifest = {
                **{key: value for key, value in candidate.items() if key != "checkpoint_id"},
                **({"round_policy": policy.rounds.export()} if policy.rounds else {}),
                "policy": DYNAMIC_POLICY if policy.rounds else "unanimous-pilot-v1", "generation": active["generation"] + 1,
                "evaluation_dataset_ids": state["evaluation_dataset_ids"],
                "aggregation": round_manifest["method"],
                "contributors": sorted(
                    ({"agent_id": row["agent_id"], "contribution_id": row["contribution_id"]}
                     for row in contributors), key=lambda row: row["agent_id"],
                ),
            }
            if policy.education:
                from .education import advance, measure, progress, verify_assignment, proof_from
                from .enrollment import current, VERSION
                education = current(policy.education, active)
                leases = {}
                windows = {}
                for path in contributions:
                    signed = json.loads((path / "manifest.json").read_text())
                    windows[signed["agent_id"]] = verify_assignment(education, active, signed)
                    if education["version"] == VERSION:
                        leases[signed["agent_id"]] = proof_from(signed)
                stage = progress(active)["stage"]
                manifest["education"] = advance(education, active, windows,
                                                measure(parent_model, tokenizer, stage),
                                                measure(model, tokenizer, stage), leases=leases)
                policy.check_manifest(manifest, active)
            vote_key = active["model_id"] + "/" + signer
            vote = "sha256:" + sha256_bytes(canonical_json(manifest))
            votes = state.setdefault("votes", {})
            if vote_key in votes and votes[vote_key] != vote:
                raise ValueError("validator already signed a different candidate for this parent")
            if policy.rounds:
                signing_record(identity_path, active["model_id"], "approval", vote,
                               endorsements=(policy.education or {}).get("endorsements", ()))
            votes[vote_key] = vote
            self._write(state)
            return {"manifest": manifest, "approval": sign_approval(manifest, identity_path, losses, individual)}

    def activate(self, run: Path, manifest: dict[str, Any], approvals: list[dict[str, Any]]) -> dict[str, Any]:
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.read()
            active = state["active"]
            if manifest.get("model_id") == active["model_id"]:
                accepted = next(
                    (event for event in state["history"] if event["action"] in {"activate", "synchronize"}
                     and event["model"]["model_id"] == active["model_id"]), None,
                )
                if accepted is None or accepted["manifest"] != manifest:
                    raise ValueError("activation replay does not match the accepted manifest")
                verify_approvals(manifest, approvals, set(state["members"]))
                verified = model_identity(Path(active["run"]), active["parent_model_id"])
                if any(active.get(field) != value for field, value in verified.items()):
                    raise ValueError("active checkpoint no longer matches the accepted model")
                return active
            parent = active["model_id"]
            if any(event["action"] in {"activate", "synchronize"} and event["from"] == parent for event in state["history"]):
                raise ValueError("a child of this generation was already accepted; rollback is local")
            identity = model_identity(run, parent)
            _, metadata = read_checkpoint_metadata(run)
            if (
                manifest.get("generation") != active["generation"] + 1
                or manifest.get("evaluation_dataset_ids") != state["evaluation_dataset_ids"]
                or any(manifest.get(field) != value for field, value in identity.items() if field != "checkpoint_id")
                or identity["architecture"] != active["architecture"]
                or identity["tokenizer_id"] != active["tokenizer_id"]
                or metadata["parent_checkpoint_ids"] != [active["checkpoint_id"]]
            ):
                raise ValueError("candidate does not match the active lineage and evaluation policy")
            from .synchronization import SyncPolicy
            SyncPolicy.from_registry(state).check_manifest(manifest, active)
            verify_approvals(manifest, approvals, set(state["members"]))
            selected = {**identity, "run": str(run.resolve()), "generation": manifest["generation"]}
            if "education" in manifest:
                selected["education"] = manifest["education"]
            state["history"].append({"action": "activate", "from": parent, "model": selected,
                                     "manifest": manifest, "approvals": approvals})
            state.update(previous=active, active=selected)
            self._write(state)
            return selected

    def install_verified(self, run: Path, policy: Any, chain: list[dict[str, Any]],
                         expected_active: dict[str, Any] | None) -> dict[str, Any]:
        from .checkpoint_sync import _verified_run
        from .synchronization import SyncPolicy

        if not chain:
            raise ValueError("a signed generation is required for checkpoint installation")
        latest = policy.verify_chain(chain)
        selected = _verified_run(run, latest)
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = self.read()
            except (FileNotFoundError, json.JSONDecodeError):
                state = None
            if (state["active"] if state else None) != expected_active:
                raise ValueError("registry selection changed during synchronization")
            if state is None:
                state = {"version": 1, **policy.export(), "active": None, "previous": None, "history": []}
            elif SyncPolicy.from_registry(state) != policy:
                raise ValueError("registry trust policy changed during synchronization")
            certificates = {record["manifest"]["model_id"]: record for record in chain}
            if expected_active and expected_active["generation"] > 0 and expected_active["model_id"] not in certificates:
                raise ValueError("synchronization would leave the verified local lineage")
            present = {event["model"]["model_id"]: event for event in state["history"]
                       if event["action"] in {"activate", "synchronize"}}
            for record in chain:
                manifest = record["manifest"]
                model_id = manifest["model_id"]
                model = {key: manifest[key] for key in ("model_id", "parent_model_id", "weight_hash",
                         "architecture", "tokenizer_id", "version", "generation")}
                if "education" in manifest:
                    model["education"] = manifest["education"]
                event = present.get(model_id)
                if event is None:
                    event = {"action": "synchronize", "from": manifest["parent_model_id"],
                             "model": model, **record}
                    state["history"].append(event)
                elif event["manifest"] != manifest:
                    raise ValueError("synchronization conflicts with a locally accepted certificate")
                if model_id == selected["model_id"]:
                    event["model"] = selected
            previous = expected_active if expected_active and expected_active["model_id"] != selected["model_id"] else state["previous"]
            state.update(active=selected, previous=previous)
            self._write(state)
            return selected

    def recover_corrupt_model(self, checkpoint_id: str) -> dict[str, Any]:
        """Recover only if the failed checkpoint is still selected."""
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.read()
            failed = state["active"]
            if failed["checkpoint_id"] != checkpoint_id:
                return failed
            candidates = [state["seed"], *(event["model"] for event in state["history"])]
            for model in sorted(candidates, key=lambda row: row["generation"], reverse=True):
                if "run" not in model or model["generation"] >= failed["generation"]:
                    continue
                try:
                    verified = model_identity(Path(model["run"]), model["parent_model_id"])
                except (OSError, ValueError, RuntimeError):
                    continue
                if any(model.get(field) != value for field, value in verified.items()):
                    continue
                state["history"].append({"action": "rollback", "reason": "corrupt_checkpoint",
                                         "from": failed["model_id"], "model": model})
                state.update(previous=failed, active=model)
                self._write(state)
                return model
            raise ValueError("no earlier verified checkpoint is available for recovery")

    def rollback(self, model_id: str) -> dict[str, Any]:
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            state = self.read()
            models = [state["seed"], *(entry["model"] for entry in state["history"])]
            selected = next((model for model in models if model["model_id"] == model_id), None)
            if selected is None or "run" not in selected or selected["generation"] >= state["active"]["generation"]:
                raise ValueError("rollback requires an earlier accepted model")
            verified = model_identity(Path(selected["run"]), selected["parent_model_id"])
            if any(selected.get(field) != value for field, value in verified.items()):
                raise ValueError("rollback checkpoint no longer matches the verified model")
            state["history"].append({"action": "rollback", "reason": "user_requested", "from": state["active"]["model_id"], "model": selected})
            state.update(previous=state["active"], active=selected)
            self._write(state)
            return selected
