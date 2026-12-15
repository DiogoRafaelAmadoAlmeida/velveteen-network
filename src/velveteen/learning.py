"""Bounded two-member learning driven by the Holochain peer loop."""
from __future__ import annotations

import fcntl
import json
import time
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature

from .config import TrainingConfig
from .dataset import canonical_json, load_prepared_dataset
from .federation import aggregate_contributions, create_contribution
from .generations import ActiveModelRegistry, model_identity, verify_approval_signature, verify_approvals
from .identity import agent_id_from_public_key, load_identity, public_key_bytes
from .peer_transport import _bundle_manifest, _profile_map, publish_contribution_bundle


class Learning:
    def __init__(
        self, registry: Path, identity: Path, dataset: Path, evaluation: list[Path],
        root: Path, steps: int, threads: int, rounds: int, cooldown: int,
        training_timeout: int = 300, *, sync_policy: Any = None, storage_mib: int = 512,
    ) -> None:
        if not (1 <= steps <= 100 and 1 <= threads <= 4 and 0 <= rounds <= 1000000 and cooldown >= 15):
            raise ValueError("learning requires 1–100 steps, 1–4 threads, 0–1000000 target generations (0 for continuous operation), and at least 15 seconds cooldown")
        if not 10 <= training_timeout <= 3600:
            raise ValueError("training timeout must be 10–3600 seconds")
        self.training_timeout = training_timeout
        self.retry_after = 0.0
        self.failures = 0
        self.policy = sync_policy
        self.dynamic = bool(sync_policy and sync_policy.rounds)
        if not 16 <= storage_mib <= 8192:
            raise ValueError("learning storage must be 16–8192 MiB")
        self.storage = storage_mib * 1024**2
        self.round_entries = {}
        self.parent = None
        self.contributor_ids = set()
        self.registry = ActiveModelRegistry(registry)
        self.identity = identity
        self.dataset = dataset
        self.evaluation = evaluation
        self.root = root
        self.steps = steps
        self.threads = threads
        self.rounds = rounds
        self.cooldown = cooldown
        if sync_policy is None:
            state = self.registry.read()
            self.members = set(state["members"])
            evaluation_ids = state["evaluation_dataset_ids"]
        else:
            self.members = set(sync_policy.members)
            evaluation_ids = list(sync_policy.evaluation_datasets)
        self.agent = agent_id_from_public_key(public_key_bytes(load_identity(identity)))
        self.validator = self.agent in self.members
        if not self.validator and not self.dynamic:
            raise ValueError("local identity is outside learning membership")
        if self.validator and [load_prepared_dataset(path).manifest["dataset_id"] for path in evaluation] != evaluation_ids:
            raise ValueError("learning evaluation datasets differ from registry policy")
        if load_prepared_dataset(dataset).manifest["dataset_id"] in evaluation_ids:
            raise ValueError("training and evaluation datasets must be independent")

    def _status(self, status: str, **fields: Any) -> None:
        if "entries" in fields:
            self.round_entries = fields.pop("entries")
        fields.update(entries=self.round_entries, parent_model_id=self.parent,
                      participant_role="validator" if self.validator else "training contributor")
        path = self.registry.path.with_suffix(".learning-status.json")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(canonical_json({"status": status, "at": time.time(), **fields}))
        temporary.replace(path)

    def tick(self, client: Any, shared: Path) -> None:
        if time.monotonic() < self.retry_after:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with self.registry.path.with_suffix(".learner.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            try:
                self._tick(client, shared)
                self.failures = 0
            except Exception as exc:
                self.failures += 1
                self.retry_after = time.monotonic() + min(300, 15 * 2 ** min(self.failures - 1, 5))
                self._status("error", message=str(exc)[:300])
                raise

    def _tick(self, client: Any, shared: Path) -> None:
        state = self.registry.read()
        active = state["active"]
        parent = active["model_id"]
        if self.parent != parent:
            self.parent = parent
            self.round_entries = {}
            self.contributor_ids.clear()
        # A local rollback intentionally stops automatic progress from the earlier model.
        if (self.registry.path.with_suffix(".paused").exists() or (self.rounds and active["generation"] >= self.rounds)
                or state["history"] and state["history"][-1].get("reason") == "user_requested"):
            self._status("paused" if self.registry.path.with_suffix(".paused").exists() else "idle")
            return
        if self.registry.path.stat().st_mtime + self.cooldown > time.time() and state["history"]:
            self._status("cooldown", next_round_at=self.registry.path.stat().st_mtime + self.cooldown)
            return
        if (self.root / parent[7:] / "rejected").exists():
            return
        usage = sum(path.stat().st_size for path in self.root.rglob("*") if path.is_file())
        if usage >= self.storage:
            raise ValueError("learning storage limit reached; archive old artifacts before resuming")
        base = Path(active["run"])
        root = self.root / parent[7:]
        root.mkdir(parents=True, exist_ok=True)
        local = root / "local-update"
        if not local.exists():
            author = client.local_agent_pubkey()
            entries = client.list_contributions(parent)
            if any(row.get("holochain_agent_pubkey") == author
                   and row.get("contribution", {}).get("agent_id") == self.agent for row in entries):
                if not self.validator:
                    self._status("published", message="Publication already exists for the current parent.")
                    return
                raise ValueError("this node already published an update for this parent; restore its saved learning directory")
            self._status("training")
            create_contribution(
                base_run=base, dataset_dir=self.dataset, identity_path=self.identity,
                output_dir=local, network_parent_id=parent,
                training_deadline=time.monotonic() + self.training_timeout, agent_name="Velveteen continuous learning",
                training_config=TrainingConfig(steps=self.steps, num_threads=self.threads, batch_size=2,
                                               eval_interval=self.steps, eval_batches=1),
            )
        published = root / "published"
        if not published.exists():
            if self.registry.path.with_suffix(".paused").exists() or self.registry.read()["active"] != active:
                return
            if self.dynamic:
                # A child certificate may have appeared while local training ran.
                if self.policy.discover_from(client, active):
                    self._status("awaiting_synchronization")
                    return
            self._status("publishing")
            publish_contribution_bundle(
                bundle_dir=local, base_run=base, identity_path=self.identity, share_dir=shared,
                holochain=client, network_parent_id=parent,
            )
            published.touch()
        if not self.validator:
            self.contributor_ids.add(self.agent)
            self._status("published", contribution_id=_bundle_manifest(local, verify_delta=False)["contribution_id"])
            return
        peer = next(iter(self.members - {self.agent}))
        profiles = _profile_map(client.list_peer_profiles())
        if peer not in profiles:
            return
        selected = None
        if self.dynamic:
            from .rounds import select_round
            selected = select_round(self, client, shared, root, active, profiles)
            if selected is None:
                return
            bundles = [shared / cid[7:] for cid in selected.values()]
        else:
            records = client.list_contributions(parent)
            authorized = {
                row["contribution"]["contribution_id"]
                for row in records if row["holochain_agent_pubkey"] == profiles[peer]["holochain_agent_pubkey"]
                and row["contribution"]["agent_id"] == peer
            }
            remote = []
            for contribution_id in sorted(authorized):
                if len(contribution_id) != 71 or not contribution_id.startswith("sha256:") or any(
                    char not in "0123456789abcdef" for char in contribution_id[7:]
                ):
                    continue
                path = shared / contribution_id[7:]
                if not path.is_dir():
                    continue
                manifest = _bundle_manifest(path, verify_delta=False)
                if manifest["agent_id"] == peer and manifest["contribution_id"] == contribution_id:
                    remote.append(path)
            # Multiple signed updates from one pilot member are ambiguous. Stop this round.
            if len(authorized) > 1:
                raise ValueError("trusted peer published conflicting updates for the same parent")
            if not remote:
                self._status("waiting_for_contribution", contributions=1)
                return
            bundles = [local, remote[0]]
        candidate = root / "candidate"
        rejected = root / "rejected"
        vote_path = root / "vote.json"
        if not vote_path.exists():
            try:
                self._status("evaluating", contributions=len(bundles))
                if not candidate.exists():
                    aggregate_contributions(
                        base_run=base, contribution_dirs=bundles, trusted_agent_ids=set(selected) if selected else self.members,
                        max_update_norm=self.policy.rounds.max_update_norm if selected else 10.0,
                        evaluation_dataset_dir=self.evaluation[0], output_dir=candidate,
                        max_regression=0, network_parent_id=parent,
                    )
                envelope = self.registry.evaluate_and_sign(
                    candidate, self.identity, self.evaluation, bundles, network_parent_id=parent, selected=selected,
                )
            except ValueError as exc:
                rejected.write_text(str(exc), encoding="utf-8")
                raise
            temporary = vote_path.with_suffix(".tmp")
            temporary.write_bytes(canonical_json(envelope))
            temporary.replace(vote_path)
        envelope = json.loads(vote_path.read_text(encoding="utf-8"))
        manifest = envelope["manifest"]
        client.call("publish-generation-vote", vote={
            "parent_model_id": parent, "envelope_json": canonical_json(envelope).decode("utf-8"),
        })
        votes = {}
        conflict = False
        for record in client.call("list-generation-votes", parent_model_id=parent):
            if record["author"] != profiles[peer]["holochain_agent_pubkey"]:
                continue
            try:
                remote_vote = json.loads(record["envelope_json"])
                approval = remote_vote["approval"]
                remote_manifest = remote_vote["manifest"]
                if verify_approval_signature(remote_manifest, approval) != peer:
                    continue
                if remote_manifest.get("parent_model_id") != parent:
                    continue
                if remote_manifest != manifest:
                    conflict = True
                    continue
                verify_approvals(manifest, [envelope["approval"], approval], self.members)
                votes[approval["signature"]] = approval
            except (InvalidSignature, KeyError, TypeError, ValueError):
                continue
        if conflict:
            raise ValueError("trusted validator signed a conflicting candidate for the active parent")
        if not votes:
            self._status("waiting_for_approval", approvals=1, contributions=len(bundles))
            return
        if model_identity(candidate, parent)["model_id"] != manifest["model_id"]:
            raise ValueError("candidate no longer matches approved weights")
        selected = self.registry.activate(candidate, manifest, [envelope["approval"], next(iter(votes.values()))])
        self._status("activated", approvals=2, contributions=len(bundles))
        print(json.dumps({"status": "generation_activated", "generation": selected["generation"],
                          "model_id": selected["model_id"], "parent_model_id": parent,
                          "checkpoint_id": selected["checkpoint_id"], "losses": envelope["approval"]["losses"]}),
              flush=True)
