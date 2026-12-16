"""Opt-in schema 5 activation for a certified tree of contiguous scheduling pages.

A root layout quorum attests to its direct child commitments. The result quorum
checks those children, their proofs, disjoint ranges and FP64 payloads in
PrefixReduction.combine. Replay checks these attestations against the pinned
parent, without fetching individual contributors or old tensor sets.
"""
from . import scheduling
from .authority import Authority
from .dataset import canonical_json
from .enrollment import digest
from .generations import _id
from .parallel_reduction import OPEN_RULES, validate_losses
from .parallel_registry import ParallelRegistry
from .prefix_reduction import PrefixMetadata, PrefixReduction, plan_slot
from .synchronization import IDENTITY_FIELDS, SyncPolicy, _model_id


def _root(auth, parent, result, certificate):
    if (auth.charter["rules"] != OPEN_RULES or not isinstance(certificate, dict)
            or set(certificate) != {"layout", "layout_proof", "proof"}):
        raise ValueError("an explicit prefix charter and both root proofs are required")
    layout = certificate["layout"]
    if (not isinstance(layout, dict) or layout.get("prefix") != "" or not layout.get("children")
            or not isinstance(result, dict)):
        raise ValueError("expected a nonempty root branch")
    tree = PrefixMetadata(auth, parent)
    auth.verify(parent, *plan_slot(""), digest(layout), certificate["layout_proof"])
    tree.verify_metadata(layout, result, certificate["proof"])
    summary, children = result["summary"], layout["children"]
    first, last = summary["first_shard"], summary["last_shard"]
    if (summary["count"] < 2 or len(children) > summary["groups"]
            or len(set(children.values())) != len(children)
            or first != last and last.startswith(first)):
        raise ValueError("invalid root participation or overlapping prefix ranges")
    # Reserved ranges include excluded work. A hole blocks the cursor in that
    # lane even if later workers in the same lane contributed successfully.
    missing = layout["assigned"] - summary["count"]
    spans = summary["lanes"].values()
    skipped = sum(end-start for start, end, _ in spans) - summary["windows"]
    holes = sum(through < end for _, end, through in spans)
    if not (missing <= skipped <= 800*missing and holes <= missing and bool(holes) == bool(missing)):
        raise ValueError("accepted work or cursor holes differ from the reservation")
    return summary


def candidate(reduction, sums, result, root_certificate, target):
    """Independently verify and stage one root. Only final quorum can install it."""
    _root(reduction.auth, reduction.parent, result, root_certificate)
    checked = reduction.empty()
    PrefixReduction._accumulate(checked, result, sums)
    return reduction._finish(checked, result, target)


def verify_manifest(auth, parent, manifest, root_certificate):
    """Check all activation evidence except the final ballot, verified by Authority.accept."""
    expected = {*IDENTITY_FIELDS, "model_id", "policy", "generation", "protocol", "education", "losses", "root"}
    if (not isinstance(manifest, dict) or set(manifest) != expected
            or type(manifest["protocol"]) is not int or manifest["protocol"] != 5
            or type(manifest["generation"]) is not int or manifest["generation"] != parent["generation"] + 1
            or manifest["policy"] != auth.policy or manifest["parent_model_id"] != parent["model_id"]
            or any(canonical_json(manifest[k]) != canonical_json(parent[k])
                   for k in ("architecture", "tokenizer_id", "version"))
            or not _id(manifest["weight_hash"]) or manifest["weight_hash"] == parent["weight_hash"]
            or manifest["model_id"] != _model_id(manifest)):
        raise ValueError("invalid prefix successor identity")
    summary = _root(auth, parent, manifest["root"], root_certificate)
    losses = manifest["losses"]
    fields = {"dataset_id", "parent_loss", "candidate_loss"}
    if (not isinstance(losses, list) or any(not isinstance(row, dict) or set(row) != fields for row in losses)
            or "losses" in parent and [r["candidate_loss"] for r in parent["losses"]]
            != [r["parent_loss"] for r in losses]):
        raise ValueError("inconsistent prefix holdout evidence")
    validate_losses(auth.network, losses)
    state = manifest["education"]
    if not isinstance(state, dict) or not {"before", "after"} <= state.keys():
        raise ValueError("missing curriculum evidence")
    progress = scheduling.advance_summary(parent, auth.network.education, summary, state["before"], state["after"])
    if canonical_json(state) != canonical_json(progress):
        raise ValueError("invalid prefix curriculum or approved input count")


class OpenRegistry(ParallelRegistry):
    """Select the new rule set explicitly. Existing registries keep their original authority."""

    def authority(self):
        network = self.network.export()
        if (network["schema"] != 4 or SyncPolicy.parse(network) != self.network
                or self.charter["generation"] != 0):
            raise ValueError("an authenticated enrollment policy at the seed is required")
        return Authority(self.network, self.charter, self.approvals, rules=OPEN_RULES)

    def replay(self, records):
        auth = self.authority()
        parent = self.network.seed
        for record in records:
            if (not isinstance(record, dict) or record.get("action", "committee") != "committee"
                    or set(record) - {"action"} != {"manifest", "certificate", "root_certificate"}):
                raise ValueError("invalid prefix history record")
            parent = auth.accept(parent, record["manifest"], record["certificate"],
                                 lambda p, m: verify_manifest(auth, p, m, record["root_certificate"]))
        return auth, parent
