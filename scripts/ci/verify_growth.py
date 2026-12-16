"""Offline checks for disposable public certificates. Never loads remote weights."""
import json
from pathlib import Path

from velveteen import committees as cm
from velveteen.catalog import CATALOG_HASH, SPLITS
from velveteen.education import assignment, provenance
from velveteen.enrollment import digest, epoch, verify as verify_lease
from velveteen.synchronization import SyncPolicy
from velveteen.language_data import APPROVED_SOURCES

ROOT = Path(__file__).resolve().parents[2]/"evidence"/"growth-v1"


def verify_control(control, count=None):
    charter = SyncPolicy.parse(control["policy"]).education
    if (control["trust_pin"] != charter["previous"] or charter["generation"] != 0
            or epoch(charter, 31) != 0 or epoch(charter, 32) != 1):
        raise ValueError("unexpected control trial trust pin or epoch")
    verify_lease(charter, control["agent"], 31, control["lease"])
    try:
        verify_lease(charter, control["agent"], 32, control["lease"])
    except ValueError:
        pass
    else:
        raise ValueError("expired proof accepted")
    if count is not None:
        if (len(control["grants"]) != count or control["grants"][control["agent"]] != control["lease"]
                or control["max_concurrent_conductors"] != 3+count):
            raise ValueError("unexpected grant population")
        for agent, proof in control["grants"].items():
            verify_lease(charter, agent, 0, proof)
        print("Verified grants against an unchanged policy:", count)


def verify_training(network):
    policy = SyncPolicy.parse(network["policy"])
    chain = network["certificates"]
    tip = policy.verify_chain(chain)
    late = network["late"]
    if (policy.export()["schema"] != 4 or len(chain) != 3 or len(network["weights"]) != 5
            or set(network["weights"].values()) != {tip["weight_hash"]}
            or late == network["second"] or {late, network["second"]} & set(policy.education["legacy"]["roster"])
            or any(late in row["manifest"]["education"]["windows"] for row in chain[:-1])
            or late not in tip["education"]["windows"] or network["second"] in tip["education"]["windows"]):
        raise ValueError("unexpected late enrollment, weights or policy")
    education = tip["education"]
    windows = education["windows"][late]
    if windows % 2:
        raise ValueError("expected two-window batches")
    late_plan = assignment(policy.education, chain[1]["manifest"], late, windows//2, 2, lease=education["leases"][late])
    local = network.get("late_lesson")
    if (not local or local["acquisition"]["status"] != "downloaded"
            or local["dataset"] != provenance(late_plan)["dataset_id"]
            or local["reader"] != late_plan["reader"]
            or local["acquisition"]["catalog"] != CATALOG_HASH
            or local["acquisition"]["bytes"] != APPROVED_SOURCES[local["reader"]].expected_bytes
            or local["processed"] != windows * tip["architecture"]["context_length"]):
        raise ValueError("late lesson differs from certified assignment")
    print("V3 inputs", education["tokens"], "late reader", late_plan["reader"], "weights", tip["weight_hash"])
    return tip


def verify_reviews(reviews, readers, sources):
    original = SyncPolicy.parse(reviews["policy"])
    review = cm.Review(original, reviews["charter"], reviews["delegations"])
    if (readers["catalog"] != CATALOG_HASH or readers["datasets"] != SPLITS
            or readers["seed"] != original.seed["model_id"]
            or readers["C"]["weight_hash"] != readers["D"]["weight_hash"]
            or readers["C"]["losses"] != readers["D"]["losses"] or readers["max_abs_difference"] != 0
            or len(reviews["certificates"]) != len(sources)
            or {r["source"] for r in reviews["certificates"]} != sources):
        raise ValueError("reader experiment or aggregation measurements disagree")
    for record in reviews["certificates"]:
        losses = record["measurements"]
        if losses != readers["individual"][record["source"]]["independent"]:
            raise ValueError("review losses differ from individual measurements")
        verified = review.verify(original.seed, record["statement"]["subject"], digest(losses), record["signatures"])
        if any(verified[k] != record[k] for k in verified):
            raise ValueError("signed review mismatch")
    print("Verified review signatures for", sorted(sources))


def verify(root):
    def load(name):
        return json.loads((root/name).read_text())

    verify_control(load("coordination.json"))
    verify_training(load("network.json"))
    readers = load("readers.json")
    verify_reviews(load("reviews.json"), readers, set(SPLITS))
    verify_control(load("nine-grants.json"), 9)
    verify_control(load("keyed.json"), 1)
    trial = load("training.json")
    tip = verify_training(trial)
    metrics = load("metrics.json")
    if metrics["model_id"] != tip["model_id"]:
        raise ValueError("counters refer to another trial")
    if __package__:
        from .growth_metrics import allocation
    else:
        from growth_metrics import allocation
    policy = SyncPolicy.parse(trial["policy"])
    expected = [allocation(policy.education, loss, balanced=paired)
                for loss in (.1, .3, .5) for paired in (False, True)]
    if metrics["simulation_only"] != expected:
        raise ValueError("could not reproduce the paired workload simulation")
    print("Replayed six simulated lesson allocation conditions.")
    verify_reviews(load("committee.json"), readers, {"pg-reader-14668"})


if __name__ == "__main__":
    verify(ROOT)
