"""Independently verify the public drill certificates without a network or local credentials."""
import json
from pathlib import Path

from velveteen.synchronization import SyncPolicy


def verify(root):
    report = json.loads((root / "network.json").read_text())
    policy = SyncPolicy.parse(report["policy"])
    certificates = report["certificates"]
    latest = policy.verify_chain(certificates)
    if not policy.education or latest["generation"] != 3:
        raise ValueError("expected three approved educational generations")
    seed = json.loads((root / "replay.json").read_text())["seed"]
    if any(policy.seed[key] != seed[key] for key in ("tokenizer_id", "model_id", "weight_hash", "architecture")):
        raise ValueError("network did not start from the measured language seed")
    if set(report["weights"].values()) != {latest["weight_hash"]} or len(report["weights"]) != 4:
        raise ValueError("recorded final weights disagree")
    learner, late = report["contributor"], report["late"]
    if {learner, late} & policy.members or len({learner, late}) != 2:
        raise ValueError("unexpected participant roles")
    assignments = [r["manifest"]["education"]["windows"] for r in certificates]
    if (set(assignments[0]) != policy.members | {learner} or learner not in assignments[1]
            or late in assignments[1] or set(assignments[2]) != {learner, late}):
        raise ValueError("missing initial, continuous or late contribution")
    approved = json.loads((root / "approved.json").read_text())
    if (approved["model"], approved["weight_hash"], approved["tokenizer"], approved["input_tokens"]) != (
            latest["model_id"], latest["weight_hash"], latest["tokenizer_id"], latest["education"]["tokens"]):
        raise ValueError("the literary measurements refer to a different generation")
    results = json.loads((root / "exam.json").read_text())["results"]
    for label, model in (("seed", seed), ("approved_v3", latest),
                         ("foundations", json.loads((root / "replay.json").read_text())["candidate"]),
                         ("conversation", json.loads((root / "dialogue.json").read_text())["candidate"])):
        result = results[label]
        if (result["weight_hash"] != model["weight_hash"] or result["tokenizer"] != latest["tokenizer_id"]
                or result["cases"] != 42 or result["exact"] != sum(r["exact"] for r in result["metrics"].values())):
            raise ValueError("inconsistent frozen exam report")
    saved, resumed = report["interrupted_lesson"]
    if (saved["checkpoint_id"] not in resumed["parent_checkpoint_ids"] or saved["step"] != 5
            or resumed["step"] != 12 or saved["dataset_id"] != resumed["dataset_id"]):
        raise ValueError("inconsistent interrupted lesson metadata")
    print("Both signatures and signed retention, cursor and input-count transitions verified at V1–V3.")
    print("Final model", latest["model_id"], "approved input tokens", latest["education"]["tokens"])


if __name__ == "__main__":
    verify(Path(__file__).resolve().parents[2] / "evidence/continuous-education-v1")
