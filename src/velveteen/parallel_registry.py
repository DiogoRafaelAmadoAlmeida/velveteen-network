"""Experimental, separately pinned registry. Legacy registries cannot be opened here."""
from pathlib import Path

from .authority import Authority
from .checkpoint_sync import _verified_run
from .dataset import canonical_json, sha256_bytes
from .generations import ActiveModelRegistry
from .learning_control import exclusive, read
from .parallel_reduction import RULES, verify_manifest


class ParallelRegistry(ActiveModelRegistry):
    def __init__(self, path, network, charter, approvals):
        super().__init__(path)
        self.network, self.charter, self.approvals = network, charter, sorted(approvals)
        self.members, self.education = network.members, network.education
        self.policy = sha256_bytes(canonical_json(self.export()))
        self.authority()  # Fail before touching any existing paths.

    def export(self):
        return {"schema": 5, "network": self.network.export(), "charter": self.charter,
                "endorsements": self.approvals}

    def authority(self):
        return Authority(self.network, self.charter, self.approvals, rules=RULES)

    def read(self):
        state = read(self.path)
        if not state or state.get("version") != 5 or state.get("policy") != self.policy:
            raise ValueError("missing or incompatible committee registry")
        return state

    def replay(self, records):
        auth = self.authority()
        parent = self.network.seed
        if self.charter["generation"] != 0:
            raise ValueError("lab registry requires the dual-authorized seed anchor")
        for record in records:
            parent = auth.accept(parent, record["manifest"], record["certificate"],
                lambda p, m: verify_manifest(auth, p, m, record["root_certificate"]))
        return auth, parent

    def selected_tip(self, state):
        """Check the entire archive, even when serving an earlier checkpoint locally."""
        _, tip = self.replay(state["history"])
        if not state.get("rolled_back"):
            return tip
        generation = state["active"]["generation"]
        if type(generation) is not int or not 0 <= generation < tip["generation"]:
            raise ValueError("invalid rollback position")
        return self.network.seed if not generation else state["history"][generation-1]["manifest"]

    def checked_training_state(self):
        state = self.read()
        if state.get("rolled_back"):
            raise ValueError("resynchronize to the certified head before training")
        tip = self.selected_tip(state)
        if _verified_run(Path(state["active"]["run"]), tip) != state["active"]:
            raise ValueError("training requires a verified active checkpoint and curriculum")
        return state

    def _select_previous(self, *, expected_checkpoint=None, model_id=None):
        with exclusive(self.lock_path, wait=True):
            state = self.read()
            failed = state["active"]
            if expected_checkpoint is not None and failed["checkpoint_id"] != expected_checkpoint:
                return failed
            tip = self.selected_tip(state)
            earlier = state.get("previous")
            if (state.get("rolled_back") or not earlier or earlier["generation"] >= tip["generation"]
                    or model_id is not None and model_id != earlier["model_id"]):
                raise ValueError("no earlier retained certified checkpoint matches")
            state.update(active=earlier, previous=failed, rolled_back=True)
            verified = _verified_run(Path(earlier["run"]), self.selected_tip(state))
            if verified != earlier:
                raise ValueError("corrupt rollback target")
            self._write(state)
            return verified

    def recover_corrupt_model(self, checkpoint_id):
        return self._select_previous(expected_checkpoint=checkpoint_id)

    def rollback(self, model_id):
        if not isinstance(model_id, str):
            raise ValueError("a prior model ID is required")
        return self._select_previous(model_id=model_id)

    def install(self, run, records):
        """Verify the complete certificate prefix and only the required weights before adoption."""
        auth, tip = self.replay(records)
        active = _verified_run(Path(run), tip)
        with exclusive(self.lock_path, wait=True):
            previous = None
            if self.path.exists():
                old = self.read()
                history = old["history"]
                self.selected_tip(old)
                if len(history) > len(records) or any(row["manifest"] != rec["manifest"]
                    for row, rec in zip(history, records)):
                    raise ValueError("conflicting or truncated committee history")
                if len(history) == len(records) and not old.get("rolled_back"):
                    if old["active"] != active:
                        raise ValueError("different local checkpoint for installed certificate")
                    return auth, active
                previous = old["active"]
            state = {"version": 5, "policy": self.policy, "active": active, "previous": previous,
                     "history": [{"action": "committee", **row} for row in records]}
            self._write(state)
        return auth, active
