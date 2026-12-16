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


def test_holochain_charter_and_ballot_replay(lab, tmp_path, monkeypatch):
    from velveteen import coordination as hc
    from velveteen.enrollment import sign
    from velveteen.identity import load_identity

    store = {}
    monkeypatch.setattr(hc, "bound", lambda client, key: None)
    monkeypatch.setattr(hc, "post", lambda client, address, data: store.setdefault(address, []).append((client, data)))
    monkeypatch.setattr(hc, "records", lambda client, address: iter(store.get(address, [])))
    keys = {}
    for i in range(4):
        key = tmp_path/f"network-reviewer-{i}"
        keys[create_identity(key)["agent_id"]] = key
    charter = {"version": cm.GOVERNANCE, "network": digest(lab.policy.export()), "eligible": sorted(keys),
               "size": 4, "quorum": 3, "faults": 1, "panels": 1, "start": 0, "end": 32}
    cm.publish_charter("a", lab.policy, charter, lab.keys[0])
    assert cm.discover("r", lab.policy) is None
    cm.publish_charter("b", lab.policy, charter, lab.keys[1])
    review, raw, proofs = cm.discover("r", lab.policy)
    assert raw == charter and len(proofs) == 2
    parent, cid, result = lab.active, digest("delta"), digest("measurements")
    a, b, c, _ = keys.values()
    for key in (a, a, b):
        cm.publish_review("r", review, parent, cid, result, key)
    assert cm.collect("a", review, parent, cid, result) is None
    cm.publish_review("r", review, parent, cid, result, c)
    assert len(cm.collect("a", review, parent, cid, result)["signatures"]) == 3
    assert cm.collect("a", review, parent, cid, digest("different")) is None
    assert cm.collect("a", review, parent, cid, result, candidate=True) is None
    altered, _ = review.statement(parent, cid, digest("different"), candidate=False)
    slot = store[cm._address(altered)]
    slot.append(("r", {"review_v1": altered, "signature": sign(load_identity(a), cm.DOMAIN, altered)}))
    with pytest.raises(ValueError, match="conflicting"):
        cm.collect("a", review, parent, cid, result)
