"""Opt-in approval support for the original Holochain transfer pilot."""
from __future__ import annotations

import json
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

from .checkpoint_sync import _durable_json, _sync_directory
from .dataset import canonical_json, load_prepared_dataset, sha256_bytes
from .generations import ActiveModelRegistry, model_identity
from .identity import agent_id_from_public_key, load_identity, public_key_bytes
from .learning_control import LearningControl, exclusive
from .pilot_head import PilotHead
from .synchronization import SyncPolicy


def pilot_root(status: Path) -> Path:
    return Path(status).expanduser().with_suffix(".approved")


def configured_head(status: Path, seed: Path) -> PilotHead | None:
    root = pilot_root(status)
    if not os.path.lexists(root):
        return None
    if root.is_symlink() or not root.is_dir() or root.stat().st_mode & 0o077:
        raise ValueError("the approved pilot directory must be a private local directory")
    return PilotHead(root, Path(seed).expanduser())


def prepare(status: Path, seed: Path) -> dict:
    """Commission only the exact existing seed. No signing or consent change."""
    root = pilot_root(status)
    root.parent.mkdir(parents=True, exist_ok=True)
    identity = {**model_identity(seed), "generation": 0}
    if not os.path.lexists(root):
        with tempfile.TemporaryDirectory(dir=root.parent) as directory:
            staged = Path(directory) / "pilot"
            staged.mkdir(mode=0o700)
            _durable_json(staged / "seed.json", identity)
            staged.rename(root)
            _sync_directory(root.parent)
    head = configured_head(status, seed)
    state = head.read()
    return {"status": state["pilot_status"], "generation": state["active"]["generation"],
            "model_id": state["active"]["model_id"]}


def enroll(status: Path, seed: Path, policy_file: Path, pin: str, identity: Path,
           dataset: Path, evaluation: list[Path], steps: int, threads: int) -> dict:
    """Pin separately authenticated validator choices while the pilot is stopped."""
    head = configured_head(status, seed)
    if not head:
        raise ValueError("prepare the pilot seed first")
    root = head.path.parent
    policy = SyncPolicy.read(policy_file)
    if (not policy.rounds or policy.education
            or pin != "sha256:" + sha256_bytes(canonical_json(policy.export()))):
        raise ValueError("expected an authenticated schema 2 policy fingerprint")
    agent = agent_id_from_public_key(public_key_bytes(load_identity(identity)))
    if agent not in policy.members:
        raise ValueError("this identity is not one of the pinned pilot validators")
    if not 1 <= steps <= 100 or not 1 <= threads <= 4:
        raise ValueError("pilot training requires 1–100 steps and 1–4 CPU threads")
    dataset_id = load_prepared_dataset(dataset).manifest["dataset_id"]
    if (dataset_id in policy.evaluation_datasets or
            [load_prepared_dataset(d).manifest["dataset_id"] for d in evaluation] != list(policy.evaluation_datasets)):
        raise ValueError("use separate training data and the exact ordered evaluation datasets")
    pinned_seed = json.loads((root / "seed.json").read_text())
    if {k: v for k, v in pinned_seed.items() if k != "checkpoint_id"} != policy.seed:
        raise ValueError("the validator policy is for a different pilot seed")
    local = {"agent": agent, "dataset": str(dataset.resolve()), "dataset_id": dataset_id,
             "evaluation": [str(d.resolve()) for d in evaluation], "steps": steps, "threads": threads}
    control = LearningControl(head.path)
    with exclusive(control.owner):
        if control.registration.exists():
            raise ValueError("preserve the existing learner and its signing decisions")
        # A retry may finish an interrupted installation only with the same choices.
        for filename, value in (("local.json", local), ("policy.json", policy.export())):
            path = root / filename
            if path.exists() and json.loads(path.read_text()) != value:
                raise ValueError("the existing pilot configuration differs")
        pin_path = root / "policy.sha256"
        if pin_path.exists() and pin_path.read_text().strip() != pin:
            raise ValueError("the existing policy fingerprint differs")
        if not (root / "policy.json").exists():
            if head.read()["pilot_status"] != "waiting_for_policy":
                raise ValueError("the pilot has already been enrolled")
            _durable_json(root / "local.json", local)
            _durable_json(root / "policy.json", policy.export())
        if not pin_path.exists():
            with pin_path.open("x") as stream:
                stream.write(pin + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            _sync_directory(root)
        if not head.path.exists():
            ActiveModelRegistry(head.path).initialize(
                seed, set(policy.members), list(policy.evaluation_datasets), round_policy=policy.rounds)
        if head.read()["pilot_status"] != "seed" or head.policy != policy:
            raise ValueError("cannot enroll over existing training history")
        control.bind(agent, policy, legacy_enabled=False)
    return {"status": "enrolled", "training_enabled": False, "generation": 0}


class _VerifiedRegistry(ActiveModelRegistry):
    """Reuse the original registry's exclusive signing and activation transactions."""

    def __init__(self, head):
        super().__init__(head.path)
        self.head = head

    def read(self):
        state = self.head.read()
        if state["pilot_status"] not in {"seed", "approved"}:
            raise ValueError("pilot training requires a verified, current generation")
        state.pop("pilot_status")
        return state


class _VoteClient:
    """Route the existing round protocol through the original hApp's remote calls."""

    def __init__(self, client, votes, parent):
        self.client, self.votes, self.parent = client, votes, parent

    def __getattr__(self, name):
        if name == "generation_page":
            raise AttributeError(name)
        return getattr(self.client, name)

    def call(self, operation, **payload):
        if operation == "list-generation-votes":
            if payload["parent_model_id"] != self.parent:
                raise ValueError("vote query does not match the selected parent")
            return self.votes.rows()
        if operation == "publish-generation-vote":
            if payload["vote"]["parent_model_id"] != self.parent:
                raise ValueError("vote does not match the selected parent")
            return self.votes.exchange(self.client, json.loads(payload["vote"]["envelope_json"]))
        return self.client.call(operation, **payload)


class PilotPeer:
    """Keep the original transfer-only peer until explicit validator enrollment."""

    def __init__(self, head, identity, agent):
        self.head, self.identity, self.agent = head, Path(identity), agent
        self.control = LearningControl(head.path)
        self.worker = self.votes = None

    def _bind(self, client, leases):
        from .learning import Learning
        from .pilot_votes import PilotVotes

        policy = self.head.policy
        root = self.head.path.parent
        settings = json.loads((root / "local.json").read_text())
        dataset = Path(settings["dataset"])
        if (self.agent != settings["agent"] or self.agent not in policy.members or
                load_prepared_dataset(dataset).manifest["dataset_id"] != settings["dataset_id"]):
            raise ValueError("pilot enrollment no longer matches the local identity or training dataset")
        worker = Learning(self.head.path, self.identity, dataset, [Path(d) for d in settings["evaluation"]],
                          root / "rounds", settings["steps"], settings["threads"], 0, 15, sync_policy=policy)
        worker.registry = _VerifiedRegistry(self.head)
        votes = PilotVotes(root / "votes", policy, self.agent)
        with ExitStack() as startup:
            startup.enter_context(exclusive(self.control.owner))
            self.control.bind(self.agent, policy, legacy_enabled=False)
            votes.start(client)
            startup.callback(votes.close)
            leases.enter_context(startup.pop_all())
        self.worker, self.votes = worker, votes

    def refresh(self, client, profiles, leases):
        state = self.head.read()
        if state["pilot_status"] == "waiting_for_policy":
            return None
        if not self.control.registration.exists():
            raise ValueError("pilot validator enrollment is incomplete")
        if profiles.get(self.agent, {}).get("holochain_agent_pubkey") != client.local_agent_pubkey():
            raise ValueError("pilot needs one current, unambiguous Holochain identity binding")
        if not self.worker:
            self._bind(client, leases)
        if self.worker.policy != self.head.policy:
            raise ValueError("the enrolled policy changed")
        active = state["active"]
        self.votes.update(profiles, active)
        if state["pilot_status"] != "rolled_back":
            if not self.control.is_set() or self.votes.pending_approval():
                self.votes.poll(client)
        return active

    def tick(self, client, inbox, incoming, active):
        if not self.worker or not active:
            return
        state = self.head.read()
        if state["active"] != active or state["pilot_status"] == "rolled_back":
            return
        if self.control.is_set():
            # A matching countersignature can arrive after Stop. Do not start
            # another lesson, sign, or publish anything on this path.
            local = self.votes.pending_approval()
            if local:
                for row in self.votes.rows():
                    remote = json.loads(row["envelope_json"])
                    if remote.get("manifest") == local["manifest"]:
                        candidate = self.worker.root / active["model_id"][7:] / "candidate"
                        self.worker.registry.activate(candidate, local["manifest"],
                                                      [local["approval"], remote["approval"]])
                        break
            return
        self.worker.transfer_errors = dict(inbox.errors)
        self.worker.tick(_VoteClient(client, self.votes, active["model_id"]), inbox.store.root, Path(incoming))
