"""Opt-in learning and independent validation driven by the Holochain peer loop."""
from __future__ import annotations

import fcntl
import json
import shutil
import time
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature

from . import enrollment
from .checkpoint import resolve_checkpoint
from .config import TrainingConfig
from .dataset import canonical_json, load_prepared_dataset
from .federation import aggregate_contributions, create_contribution
from .generations import ActiveModelRegistry, model_identity, signing_record, verify_approval_signature, verify_approvals
from .learning_control import LearningControl, read
from .checkpoint_sync import _durable_json
from .identity import agent_id_from_public_key, load_identity, public_key_bytes
from .peer_transport import _bundle_manifest, _profile_map, publish_contribution_bundle


def workload_steps(root, parent, maximum, seconds):
    """Freeze local sizing before fetching so a restart never reshapes a lesson."""
    decision = parent / "allocation.json"
    if decision.exists():
        saved = read(decision)
        if saved.get("version") != 1 or type(saved["steps"]) is not int or not 1 <= saved["steps"] <= maximum:
            raise ValueError("restore the interrupted allocation within the configured step limit")
        return saved["steps"]
    recent = read(root / "capacity.json", {})
    duration = recent.get("seconds_per_step")
    size = maximum
    if type(duration) in (float, int) and 0 < duration <= 3600:
        size = min(maximum, max(1, int(seconds / duration)))
    _durable_json(decision, {"version": 1, "steps": size})
    return size


class _PauseMarker:
    def __init__(self, path: Path):
        self.path = path

    def is_set(self) -> bool:
        return self.path.exists()


class Learning:
    def __init__(
        self, registry: Path, identity: Path, dataset: Path | None, evaluation: list[Path],
        root: Path, steps: int, threads: int, rounds: int, cooldown: int,
        training_timeout: int = 300, *, sync_policy: Any = None, storage_mib: int = 512,
        memory_mib: int = 1024, retention: int = 3, education_cache=None, batch=2,
        download_limit=524288, thermal_limit=90, rate=2097152, cache_mib=8,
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
        if not 64 <= memory_mib <= 16384:
            raise ValueError("learning memory budget must be 64–16384 MiB")
        self.memory = memory_mib * 1024**2
        self.retention = max(2, retention)
        self.storage = storage_mib * 1024**2
        self.transfer_errors = {}
        self.round_entries = {}
        self.recent_decisions = {}
        self.parent = None
        self.registry = ActiveModelRegistry(registry)
        self.education = getattr(sync_policy, "education", None)
        self.control = LearningControl(registry) if sync_policy and (self.education or rounds == 0) else None
        self.connected_validators = None
        self.stats = {}
        self.shard_cache = {}
        self.cache, self.batch, self.rate = education_cache, batch, rate
        self.lease = None
        self.lease_epoch = None
        if type(cache_mib) is not int or not 1 <= cache_mib <= 1024:
            raise ValueError("invalid educational cache budget")
        self.cache_bytes = cache_mib * 1024**2
        self.download_limit, self.thermal_limit = download_limit, thermal_limit
        if not (1 <= batch <= 8 and 40 <= thermal_limit <= 110 and 0 <= download_limit <= 16*1024**2):
            raise ValueError("invalid batch, thermal or download limits")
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
            if "education_policy" in state:
                raise ValueError("the educational registry requires its pinned synchronization policy")
            self.members = set(state["members"])
            evaluation_ids = state["evaluation_dataset_ids"]
        else:
            self.members = set(sync_policy.members)
            evaluation_ids = list(sync_policy.evaluation_datasets)
        self.agent = agent_id_from_public_key(public_key_bytes(load_identity(identity)))
        self.validator = self.agent in self.members
        if not self.validator and not self.dynamic:
            raise ValueError("local identity is outside learning membership")
        if self.education:
            if rounds or not self.cache or ("roster" in self.education and self.agent not in self.education["roster"]):
                raise ValueError("educational learning requires roster enrollment, cache and unlimited mode")
            import torch
            torch.set_num_threads(threads)
        if (self.validator or self.education) and [load_prepared_dataset(path).manifest["dataset_id"] for path in evaluation] != evaluation_ids:
            raise ValueError("learning evaluation datasets differ from registry policy")
        if not self.education and load_prepared_dataset(dataset).manifest["dataset_id"] in evaluation_ids:
            raise ValueError("training and evaluation datasets must be independent")

    def _status(self, status: str, **fields: Any) -> None:
        if self.control:
            fields["session"] = self.control.current().get("id")
            fields["stats"] = self.stats
        if "entries" in fields:
            self.round_entries = fields.pop("entries")
        fields.update(entries=self.round_entries, parent_model_id=self.parent,
                      recent_decisions=self.recent_decisions,
                      participant_role="validator" if self.validator else "training contributor")
        path = self.registry.path.with_suffix(".learning-status.json")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(canonical_json({"status": status, "at": time.time(), **fields}))
        temporary.replace(path)

    def tick(self, client: Any, shared: Path, incoming: Path | None = None) -> None:
        if self.education and not self.control.registration.exists():
            return
        if self.control and self.control.registration.exists():
            if self.control.is_set():
                self.shard_cache.clear()
                return
            if getattr(self, "blocked_session", None) == self.control.current().get("id"):
                return
        if time.monotonic() < self.retry_after:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with self.registry.path.with_suffix(".learner.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            try:
                if self.control and self.control.registration.exists() and self.control.is_set():
                    return
                self._tick(client, shared, incoming)
                self.failures = 0
            except InterruptedError as exc:
                if str(exc) in {"thermal limit", "memory limit"}:
                    self._status("cooldown", message=f"Cooling down after reaching the {exc}",
                                 next_round_at=time.time() + self.cooldown)
                else:
                    self._status("paused" if self.registry.path.with_suffix(".paused").exists() else "interrupted")
                self.retry_after = time.monotonic() + (0 if self._cancel().is_set() else self.cooldown)
            except Exception as exc:
                if self.education and isinstance(exc, (ValueError, PermissionError)):
                    self.blocked_session = self.control.current().get("id")
                    self._status("blocked", message=str(exc)[:240])
                    return
                self.failures += 1
                self.retry_after = time.monotonic() + min(300, 15 * 2 ** min(self.failures - 1, 5))
                self._status("error", message=str(exc)[:300])
                raise

    def _prune_rounds(self, state, shared, incoming):
        """Prune only owned payloads for certified old parents. Retain all signed metadata."""
        history = [e for e in state["history"] if e["action"] in {"activate", "synchronize"}]
        protected = {e["model"]["model_id"] for e in history[-self.retention:]}
        protected.update(e["model_id"] for e in (state["active"], state["previous"]) if e)
        old = {e["manifest"]["parent_model_id"] for e in history
               if e["model"]["model_id"] not in protected}
        if not old:
            return
        for parent in old:
            directory = self.root / parent[7:]
            if not directory.is_dir() or directory.is_symlink() or (directory / "pruned").exists():
                continue
            for name in ("local-update", "candidate", "resume"):
                path = directory / name
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
            (directory / "pruned").touch()
        # Incoming and advertised copies can also include previously rejected, signed updates.
        for store in (shared, incoming):
            if store is None or not store.is_dir() or store.is_symlink():
                continue
            for path in store.iterdir():
                if len(path.name) != 64 or not path.is_dir() or path.is_symlink():
                    continue
                try:
                    manifest = _bundle_manifest(path, verify_delta=False)
                except (ValueError, KeyError, OSError):
                    continue
                if manifest["contribution_id"][7:] == path.name and manifest["parent_checkpoint_id"] in old:
                    shutil.rmtree(path)

    def _recent_decisions(self, state):
        """Retain local exclusions for the dashboard across restarts and parent changes."""
        recent = {}
        for event in state["history"][-self.retention:]:
            if event["action"] not in {"activate", "synchronize"}:
                continue
            parent = event["manifest"]["parent_model_id"]
            path = self.root / parent[7:] / "evaluations.json"
            try:
                entries = json.loads(path.read_text())["entries"]
            except (OSError, ValueError, KeyError):
                continue
            incorporated = {(r["agent_id"], r["contribution_id"]) for r in event["manifest"]["contributors"]}
            excluded = []
            for key, row in entries.items():
                cid = row.get("contribution_id", key)
                if (row["agent"], cid) in incorporated:
                    continue
                excluded.append({"contribution_id": cid, "agent": row["agent"],
                                 "status": "rejected" if row["status"] == "rejected" else "excluded",
                                 "reason": row.get("reason", "outside the approved contribution set")})
            if excluded:
                recent[parent] = excluded
        return recent

    def _authorization(self, client, active):
        policy = enrollment.current(self.education, active)
        if policy["version"] != enrollment.VERSION:
            if self.agent not in policy["roster"]:
                self._status("enrollment", message="Waiting for the authorized transition generation")
                return False
            return True
        generation = active["generation"]
        interval = enrollment.epoch(policy, generation)
        proof = "validator" if self.validator else self.lease if interval == self.lease_epoch else None
        if not proof:
            proof = enrollment.fetch(client, policy, self.agent, generation)
        if not proof:
            self.stats["authorization"] = f"Waiting for enrollment · epoch {interval}"
            self._status("enrollment")
            return False
        enrollment.verify(policy, self.agent, generation, proof)
        self.lease, self.lease_epoch = proof, interval
        self.stats["authorization"] = f"Authorized · epoch {interval}"
        return True

    def _tick(self, client: Any, shared: Path, incoming: Path | None) -> None:
        state = self.registry.read()
        active = state["active"]
        parent = active["model_id"]
        if self.parent != parent:
            if self.dynamic:
                self._prune_rounds(state, shared, incoming)
                if self.validator:
                    self.recent_decisions = self._recent_decisions(state)
            self.parent = parent
            self.round_entries = {}
        if self.education:
            self._education_stats(state)
            if not self._authorization(client, active):
                return
            if self.connected_validators == 0:
                self._status("waiting_for_validators")
                return
        # A local rollback intentionally stops automatic progress from the earlier model.
        if (self.registry.path.with_suffix(".paused").exists() or (self.rounds and active["generation"] >= self.rounds)
                or state["history"] and state["history"][-1].get("reason") == "user_requested"):
            self._status("paused" if self.registry.path.with_suffix(".paused").exists() else "idle")
            return
        if self.registry.path.stat().st_mtime + self.cooldown > time.time() and state["history"]:
            self._status("cooldown", next_round_at=self.registry.path.stat().st_mtime + self.cooldown)
            return
        rejection = self.root / parent[7:] / "rejected"
        if rejection.exists():
            self._status("candidate_rejected", message=rejection.read_text()[:300])
            return
        usage = sum(path.stat().st_size for path in self.root.rglob("*") if path.is_file())
        if usage >= self.storage:
            raise OSError("Learning storage limit reached. Waiting for more space.")
        base = Path(active["run"])
        weights = (resolve_checkpoint(base) / "model.safetensors").stat().st_size
        slots = self.policy.rounds.max_contributors if self.dynamic and self.validator else 2
        if weights * (16 + slots) > self.memory:
            raise ValueError("model exceeds the configured estimated tensor memory budget")
        root = self.root / parent[7:]
        root.mkdir(parents=True, exist_ok=True)
        local = root / "local-update"
        published = root / "published"
        saved_submission = signing_record(self.identity, parent, "submission") if self.dynamic else None
        if saved_submission and not local.exists() and (shared / saved_submission[7:]).is_dir():
            local = shared / saved_submission[7:]
        if not local.exists() and not published.exists():
            author = client.local_agent_pubkey()
            entries = client.list_contributions(parent)
            if any(row.get("holochain_agent_pubkey") == author
                   and row.get("contribution", {}).get("agent_id") == self.agent for row in entries):
                if not self.dynamic:
                    raise ValueError("restore the local update for this validator and parent")
                published.touch()
            elif saved_submission:
                # The author's files were lost before a publication could be confirmed.
                # This participant can still evaluate and serve the active generation.
                self._status("missing_local_update", contribution_id=saved_submission)
                if not self.validator:
                    return
        if not local.exists() and not saved_submission and not published.exists() and not self.education:
            self._status("training")
            create_contribution(
                base_run=base, dataset_dir=self.dataset, identity_path=self.identity,
                output_dir=local, network_parent_id=parent,
                cancel=self._cancel(),
                training_deadline=time.monotonic() + self.training_timeout, agent_name="Velveteen continuous learning",
                training_config=TrainingConfig(steps=self.steps, num_threads=self.threads, batch_size=2,
                                               eval_interval=self.steps, eval_batches=1),
            )
        if self.education and not published.exists() and not saved_submission:
            if not self._lesson(active, root, local, weights, usage):
                # A rejected local lesson does not disqualify an independent validator.
                if not self.validator or not (root / "ineligible").exists():
                    return
        if not published.exists() and local.exists() and not (root/"ineligible").exists():
            if self.registry.path.with_suffix(".paused").exists() or self.registry.read()["active"] != active:
                return
            if self.dynamic:
                # A child certificate may have appeared while local training ran.
                if self.policy.discover_from(client, active):
                    self._status("awaiting_synchronization")
                    return
            if self._cancel().is_set():
                raise InterruptedError
            if self.dynamic:
                signed = _bundle_manifest(local, verify_delta=True)
                if self.education:
                    from .education import verify_assignment
                    if not self._authorization(client, active):
                        return
                    verify_assignment(self.education, active, signed)
                if self._cancel().is_set():
                    raise InterruptedError
                signing_record(self.identity, parent, "submission", signed["contribution_id"])
            self._status("publishing")
            publish_contribution_bundle(
                bundle_dir=local, base_run=base, identity_path=self.identity, share_dir=shared,
                holochain=client, network_parent_id=parent,
                max_update_norm=self.policy.rounds.max_update_norm if self.dynamic else 10.0,
                **({"cancel": self.control} if self.control and self.control.registration.exists() else {}),
            )
            published.touch()
            if self.education:
                self._education_stats(state)
        if self._cancel().is_set():
            raise InterruptedError
        if not self.validator:
            self._status("published", contribution_id=_bundle_manifest(local, verify_delta=False)["contribution_id"]
                         if local.exists() else None)
            return
        peer = next(iter(self.members - {self.agent}))
        profiles = _profile_map(client.list_peer_profiles())
        if peer not in profiles:
            self._status("waiting_for_validators")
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
        if self._cancel().is_set():
            raise InterruptedError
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
                if self._cancel().is_set():
                    raise InterruptedError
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
        if self._cancel().is_set():
            raise InterruptedError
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
        if self.education:
            self._education_stats(self.registry.read())
        self._status("activated", approvals=2, contributions=len(bundles))
        print(json.dumps({"status": "generation_activated", "generation": selected["generation"],
                          "model_id": selected["model_id"], "parent_model_id": parent,
                          "checkpoint_id": selected["checkpoint_id"], "losses": envelope["approval"]["losses"]}),
              flush=True)

    def _cancel(self):
        if self.control and self.control.registration.exists():
            return self.control
        return _PauseMarker(self.registry.path.with_suffix(".paused"))

    def _education_stats(self, state, *, scheduled_lane=None):
        from .education import dashboard_progress, progress
        from .training import _process_rss_mib
        current = progress(state["active"])
        stage = current["stage"]
        rows = [e for e in state["history"] if e["action"] in {"activate","synchronize"}
                and e["model"]["generation"] <= state["active"]["generation"]]
        local = [r for e in rows for r in e["manifest"]["contributors"] if r["agent_id"] == self.agent]
        accepted = {r["contribution_id"] for r in local}
        processed = published = completed = 0
        seen = set()
        available = None
        active = state["active"]
        stream = None
        studied = set()
        policy = enrollment.current(self.education, active)
        if policy["version"] == enrollment.VERSION:
            from .education import lane
            stream = lane(policy, active, self.agent) if scheduled_lane is None else scheduled_lane
        for path in self.root.glob("*/lesson.json"):
            lesson = read(path)
            processed += lesson["processed"]
            published += int((path.parent/"published").is_file())
            completed += int(lesson["complete"])
            if lesson.get("reader") and lesson["complete"]:
                studied.add(lesson["reader"])
            if stage == lesson["stage"] and lesson.get("lane") == stream:
                seen.update(lesson["seen"])
                available = lesson["available"]
            decisions = read(path.parent/"evaluations.json", {}).get("entries", {})
            accepted.update(row.get("contribution_id", k) for k,row in decisions.items()
                            if row["agent"] == self.agent and row.get("losses"))
        previous = self.stats if self.stats.get("generation") == state["active"]["generation"] else {}
        self.stats = {
            **{k: previous[k] for k in ("verified_reader", "assignment", "local_receipt", "receipt_generation")
               if k in previous},
            **dashboard_progress(state), "dataset": "Alice · original stories · lessons v1",
            "processed": processed,
            "coverage": [len(seen),available], "rounds": completed, "published": published,
            "accepted": len(accepted), "incorporated": len(local),
            "rss": _process_rss_mib(),
            "withheld": (self.root / state["active"]["model_id"][7:] / "ineligible").exists(),
        }

        if stream is not None:
            from .catalog import RESOURCES
            key = list(RESOURCES)[stream // 8]
            folder = self.cache/("alice" if key == "pg-alice-11" else key)
            receipt = read(folder/"acquisition.json", {})
            self.stats.update(dataset=RESOURCES[key]["title"], group=RESOURCES[key]["subject"],
                              acquisition=receipt.get("status"), acquired_bytes=receipt.get("bytes"),
                              studied_readers=sorted(studied),
                              stream=stream, cache_bytes=sum(p.stat().st_size for p in self.cache.rglob("*") if p.is_file()),
                              authorization="Validator" if self.validator else "Checking membership",
                              windows=read(self.root/active["model_id"][7:]/"allocation.json",
                                           {"steps": self.steps})["steps"] * self.batch, assigned_source=key)
            if self.lease_epoch == enrollment.epoch(self.education, active["generation"]):
                self.stats["authorization"] = f"Authorized · epoch {self.lease_epoch}"

    def parallel_lesson(self, book, lease, publish, *, prefix_summary=None):
        """One certified assignment on the same registry-bound, opt-in learner."""
        from . import scheduling
        from .learning_control import exclusive
        from .catalog import RESOURCES
        if not self.control or self.control.is_set() or not self.control.registration.exists():
            return False
        with exclusive(self.control.work):
            session = self.control.current()
            if not session["enabled"]:
                return False
            from .parallel_registry import ParallelRegistry
            if not isinstance(self.registry, ParallelRegistry):
                raise ValueError("parallel work requires an experimental registry")
            state = self.registry.checked_training_state()
            if state.get("version") != 5 or state.get("policy") != session["policy"]:
                raise ValueError("parallel work needs a separate committee-bound registry")
            active = state["active"]
            plan = scheduling.lesson(book, active, self.agent, self.education, lease)
            task = scheduling.claim(book, self.agent, plan["assignment_id"], plan["attempt"], int(time.time()))
            if task["steps"] > self.steps or task["batch"] != self.batch:
                raise ValueError("assignment exceeds local training settings")
            if prefix_summary is not None:
                # The caller verified the root layout. Check that the summary
                # describes this exact leaf before displaying its plan totals.
                if (not isinstance(prefix_summary, dict) or set(prefix_summary) != {"assigned", "groups", "prefix"}
                        or not prefix_summary["prefix"] or prefix_summary["prefix"] != book["spec"]["shard"]
                        or not scheduling._integer(prefix_summary["groups"], len(book["groups"]))
                        or not scheduling._integer(prefix_summary["assigned"],
                                                   max(len(book["assignments"]), prefix_summary["groups"]))):
                    raise ValueError("certified plan summary differs from the assignment page")
            self.parent = active["model_id"]
            self.lease = lease
            self.lease_epoch = enrollment.epoch(self.education, active["generation"])
            self._education_stats(state, scheduled_lane=plan["lane"])
            self.stats.update(protocol=5, group=str(task["group"]+1), stream=plan["lane"],
                              work_id=task["id"], attempt=task["attempt"], deadline=task["deadline"],
                              dataset=RESOURCES[plan["reader"]]["title"], assigned_source=plan["reader"],
                              reassigned=sum(t["attempt"] for t in book["assignments"].values()))
            if prefix_summary is None:
                self.stats.update(authorized=len(book["spec"]["capacities"]), scheduled=len(book["assignments"]),
                                  total_groups=len(book["groups"]))
            else:
                self.stats.update(steps=task["steps"],
                                  prefix_summary={**prefix_summary, "leaf_size": len(book["assignments"])})
            root = self.root / self.parent[7:]
            root.mkdir(parents=True, exist_ok=True)
            folder = root / "local-update"
            weights = (resolve_checkpoint(active["run"]) / "model.safetensors").stat().st_size
            usage = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
            if weights * 18 > self.memory or usage >= self.storage:
                raise ValueError("assignment exceeds local resources")
            if not self._lesson(active, root, folder, weights, usage, scheduled=(book, plan)):
                return False
            signed = _bundle_manifest(folder, verify_delta=True)
            if (self.registry.read()["active"]["model_id"] != self.parent or self.control.is_set()
                    or self.control.current()["id"] != session["id"]):
                return False
            scheduling.claim(book, self.agent, task["id"], task["attempt"], int(time.time()))
            signing_record(self.identity, self.parent, "submission", signed["contribution_id"])
            self._status("publishing")
            if self.control.is_set():
                return False
            publish(folder, signed)
            (root/"published").touch()
            self.stats.update(published=sum(1 for _ in self.root.glob("*/published")))
            self.stats["rounds"] = sum(1 for path in self.root.glob("*/lesson.json") if read(path)["complete"])
            self._status("published", contribution_id=signed["contribution_id"])
            return True

    def _lesson(self, active, root, local, weights, usage, *, scheduled=None):
        from .education import acquire, assignment, make_lesson, verify_assignment
        from .federation import evaluate_individual, evaluate_local_delta
        from .tokenizer import ByteBPETokenizer
        from .training import _process_rss_mib
        from .curriculum import CURRICULUM
        from .resources import temperature
        cancel = self._cancel()
        if cancel.is_set():
            raise InterruptedError
        if (root/"ineligible").exists():
            self._status("ineligible", message="Local update failed independent evaluation. Waiting for a new parent.")
            return False
        adaptive = self.education["version"] == enrollment.VERSION
        steps = (scheduled[0]["assignments"][self.agent]["steps"] if scheduled else
                 workload_steps(self.root, root, self.steps,
                                min(self.training_timeout * .75, self.policy.rounds.collection_seconds))
                 if adaptive else self.steps)
        self.stats["windows"] = steps * self.batch
        plan = scheduled[1] if scheduled else assignment(self.education, active, self.agent, steps, self.batch, lease=self.lease)
        base = Path(active["run"])
        losses = None
        if not local.exists():
            temp = temperature()
            if temp is not None and temp >= self.thermal_limit:
                self._status("thermal", temperature_c=temp)
                return False
            if usage + 7 * weights > self.storage or shutil.disk_usage(self.root).free < 7 * weights:
                raise OSError("Waiting for enough free training storage")
            self._status("preparing")
            if "reader" in plan:
                from .catalog import acquire_reader
                from .education import provenance
                self.stats["assignment"] = provenance(plan)["dataset_id"]
                self._status("acquiring")
                book = acquire_reader(self.cache, plan["reader"], self.download_limit, cancel, self.rate, self.cache_bytes)
                self.stats["verified_reader"] = book.manifest["dataset_id"]
            else:
                book = acquire(self.cache, self.download_limit, cancel, self.rate)
            lesson = make_lesson(self.education, active, plan, book, ByteBPETokenizer.load(base / "tokenizer.json"),
                                 cancel, self.shard_cache)
            data, _, seen, available = lesson
            resume = root / "resume"
            report = root / "lesson.json"
            existing = read(report, {})
            if existing and existing["dataset"] != data.manifest["dataset_id"]:
                raise ValueError("the interrupted lesson has different dimensions or provenance")
            started, cpu = time.monotonic(), time.process_time()
            width = self.batch * active["architecture"]["context_length"]
            previous = existing.get("processed", 0)
            total = self.stats["processed"] - previous

            def record(step, targets):
                clock = time.monotonic_ns()
                if scheduled:
                    if step == 1 or "first_step_ns" not in self.stats:
                        self.stats["first_step_ns"] = clock
                    self.stats["last_step_ns"] = clock
                elapsed = max(0.001, time.monotonic()-started)
                processed = step * width
                entry = {"stage": plan["stage"], "dataset": data.manifest["dataset_id"], "processed": processed,
                         "targets": targets, "complete": step == steps, "seen": seen if step == steps else [],
                         "available": available, "offset": plan["offset"],
                         "lane": plan.get("lane"), "reader": plan.get("reader")}
                _durable_json(report, entry)
                if adaptive and step == steps and processed > previous:
                    _durable_json(self.root/"capacity.json", {"version": 1,
                        "seconds_per_step": elapsed * width / (processed-previous)})
                self.stats.update(processed=total+processed, rate=max(0,processed-previous)/elapsed,
                                  cpu=100*(time.process_time()-cpu)/elapsed, rss=_process_rss_mib(),
                                  temperature=temperature(), step=step, steps=steps)
                self._status("training", message="Learning " + CURRICULUM[plan["stage"]]["title"].lower())
                if (self.stats["temperature"] or 0) >= self.thermal_limit:
                    raise InterruptedError("thermal limit")
                if (self.stats["rss"] or 0) * 1024**2 > self.memory:
                    raise InterruptedError("memory limit")
            if cancel.is_set():
                raise InterruptedError
            self._status("training")

            def check(updates, norm):
                nonlocal losses
                self._status("checking")
                holdouts = [load_prepared_dataset(path) for path in self.evaluation]
                if tuple(item.manifest["dataset_id"] for item in holdouts) != self.policy.evaluation_datasets:
                    raise ValueError("evaluation data changed after enrollment")
                try:
                    if norm > self.policy.rounds.max_update_norm:
                        raise ValueError("local norm exceeds the policy")
                    losses = evaluate_local_delta(base, updates, holdouts, self.policy.rounds.min_improvement, cancel)
                except ValueError as exc:
                    (root / "ineligible").write_text(str(exc)[:240])
                    raise

            try:
                create_contribution(base_run=base, dataset_dir=self.cache, identity_path=self.identity,
                    output_dir=local, network_parent_id=active["model_id"], cancel=cancel,
                    training_deadline=time.monotonic()+self.training_timeout, agent_name="Velveteen education v2" if "reader" in plan else "Velveteen education v1",
                    training_config=TrainingConfig(steps=steps, batch_size=self.batch, num_threads=self.threads,
                        learning_rate=5e-5, grad_clip=0.5, eval_interval=steps, eval_batches=1,
                        checkpoint_interval=min(20, steps)),
                    lesson=lesson, resume_dir=resume, report_step=record, before_sign=check)
            except ValueError:
                if not (root / "ineligible").exists():
                    raise
                if not scheduled:
                    self._education_stats(self.registry.read())
                self._status("ineligible")
                return False
            if not scheduled:
                self._education_stats(self.registry.read())
        if cancel.is_set():
            raise InterruptedError
        self._status("checking")
        signed = _bundle_manifest(local, verify_delta=True)
        if scheduled:
            from . import scheduling
            scheduling.verify_assignment(scheduled[0], active, self.education, self.lease, signed)
        else:
            verify_assignment(self.education, active, signed)
        # Once the complete signed delta is verified, this private scratch optimizer is superseded.
        scratch = root / "resume"
        if scratch.is_dir() and not scratch.is_symlink() and (scratch / "latest.json").is_file():
            shutil.rmtree(scratch)
        try:
            if losses is None:
                # A crash may leave an intact signed bundle without its eligibility receipt.
                losses = evaluate_individual(base, local, active["model_id"], self.evaluation, self.agent,
                                             signed["contribution_id"], self.policy.rounds.max_update_norm,
                                             self.policy.rounds.min_improvement)
        except ValueError as exc:
            (root/"ineligible").write_text(str(exc)[:240])
            self._status("ineligible", message="Local update failed independent evaluation. Waiting for a new parent.")
            return False
        _durable_json(root/"eligibility.json", losses)
        return True
