from types import SimpleNamespace
import pytest
import torch

from test_continuous_education import lab
from velveteen import committees as cm
from velveteen.enrollment import digest
from velveteen.identity import create_identity
from velveteen.reduction import reduce_updates, audit


def leaf(index, value):
    return SimpleNamespace(manifest={"agent_id": f"{index:05}", "contribution_id": digest(index),
        "parent_checkpoint_id": digest("parent"), "tokenizer_id": digest("tokenizer"),
        "model_config_sha256": "abc"}, updates={"x": torch.tensor(value, dtype=torch.float32)})


@pytest.mark.parametrize("arity", [2,3,4,8])
def test_unequal_groups_match_flat_reference_and_reject_bad_evidence(arity):
    items = [leaf(i, [i / 71, -0.003*i]) for i in range(37)]
    sums, record = reduce_updates(iter(items), fanout=arity)
    assert record["count"] == len(items)
    reference = torch.stack([x.updates["x"].double() for x in items]).mean(0)
    torch.testing.assert_close(sums["x"]/record["count"], reference, rtol=0, atol=1e-12)
    assert torch.equal(audit(iter(items), record)["x"], sums["x"])
    record["nodes"][0]["count"] += 1
    with pytest.raises(ValueError, match="evidence"):
        audit(iter(items), record)
    with pytest.raises(ValueError, match="duplicate"):
        reduce_updates(items + items[:1], fanout=arity)
    items[-1].manifest["parent_checkpoint_id"] = digest("another")
    with pytest.raises(ValueError, match="incompatible"):
        reduce_updates(items, fanout=arity)


def test_committee_changes_workload_but_never_approves(lab, tmp_path):
    keys = {}
    for i in range(12):
        path = tmp_path/f"reviewer-{i}"
        keys[create_identity(path)["agent_id"]] = path
    charter = {"version": cm.GOVERNANCE, "network": digest(lab.policy.export()), "eligible": sorted(keys),
               "size": 4, "quorum": 3, "faults": 1, "panels": 4, "start": 0, "end": 100}
    with pytest.raises(ValueError):
        cm.authorize(lab.policy, {**charter, "quorum": 2}, lab.keys[0])
    with pytest.raises(ValueError):
        cm.authorize(lab.policy, charter, lab.keys[2])
    approvals = [cm.authorize(lab.policy, charter, k) for k in lab.keys[:2]]
    with pytest.raises(ValueError):
        cm.Review(lab.policy, charter, approvals[:1]*2)
    review = cm.Review(lab.policy, charter, approvals)
    parent = lab.active
    assert len({tuple(review.panel(parent, i)) for i in range(5)}) > 1
    assert review.panel(parent, 0) != review.panel({"model_id": digest("new"), "generation": 1}, 0)
    assert set(review.panel(parent, 0)).isdisjoint(lab.policy.members)
    for candidate in (False, True):
        cid, result = digest("candidate"), digest("independent measurements")
        _, selected = review.statement(parent, cid, result, candidate=candidate)
        votes = [review.ballot(parent, cid, result, keys[a], candidate=candidate) for a in selected[:3]]
        signed = review.verify(parent, cid, result, votes, candidate=candidate)
        assert signed["missing"] == selected[3:]
        with pytest.raises(ValueError, match="quorum"):
            review.verify(parent, cid, result, votes[:2], candidate=candidate)
        with pytest.raises(ValueError, match="duplicate"):
            review.verify(parent, cid, result, votes[:1]*3, candidate=candidate)
        with pytest.raises(ValueError):
            review.verify(parent, cid, digest("forged"), votes, candidate=candidate)
        with pytest.raises(ValueError, match="already recorded"):
            review.ballot(parent, digest("other") if candidate else cid, digest("split"),
                          keys[selected[0]], candidate=candidate)
