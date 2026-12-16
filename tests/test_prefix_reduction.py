"""Synthetic updates with real disposable enrollment and committee signatures."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from test_continuous_education import lab
from test_enrollment import transitioned
from velveteen import authority, enrollment, scheduling
from velveteen.dataset import canonical_json
from velveteen.identity import create_identity
from velveteen.parallel_reduction import Reduction, RULES, depth, slot
from velveteen.prefix_reduction import PrefixReduction, plan_slot, result_slot


@pytest.fixture()
def tree(lab, tmp_path):
    network, issuer = transitioned(lab, tmp_path, quota=128)
    reviewers = {}
    for i in range(4):
        key = tmp_path / f"reviewer-{i}"
        reviewers[create_identity(key)["agent_id"]] = key
    parent = lab.active
    charter = authority.proposal(network, parent, reviewers, rules=RULES)
    votes = [authority.endorse(network, parent, charter, key) for key in lab.keys[:2]]
    auth = authority.Authority(network, charter, votes, rules=RULES)

    def certify(purpose, data):
        value = enrollment.digest(data)
        proofs = [auth.vote(parent, *purpose, value, reviewers[a]) for a in auth.panel(parent, *purpose)]
        return auth.certify(parent, *purpose, value, proofs)

    # Reuse the production group and page arithmetic, substituting only the
    # already-evaluated leaf payloads. These are not measurements of learning.
    red = object.__new__(Reduction)
    red.state, red.auth, red.network, red.parent = {"x": torch.zeros(2)}, auth, network, parent
    values = {}
    red.leaf = lambda path, agent, book, lease: (values[agent], {"agent": agent})
    forest = PrefixReduction(red)
    return SimpleNamespace(**locals())


def workers(tree, full):
    # Split the 0 prefix once. In the full case all sixteen root children are occupied.
    buckets = {k: {} for k in ("123456789abcdef" if full else "1")}
    for i in range(2048):
        key = tree.tmp_path / f"worker-{i}"
        agent = create_identity(key)["agent_id"]
        prefix = agent[7]
        if prefix == "0":
            prefix = agent[7:9]
            if sum(k.startswith("0") for k in buckets) < 2:
                buckets.setdefault(prefix, {})
        if prefix in buckets and len(buckets[prefix]) < (1 if len(prefix) == 2 else 5):
            buckets[prefix][agent] = key
        if sum(map(len, buckets.values())) == (77 if full else 7):
            return buckets
    pytest.fail("could not construct enough distinct identity prefixes")


def pages(tree, *, full=False):
    bundles, prior = {}, {}
    admitted_count = 0
    for i, (prefix, keys) in enumerate(sorted(workers(tree, full).items())):
        grants = {}
        for agent, key in keys.items():
            request = enrollment.request(tree.network.education, key, 0)
            grants[agent] = enrollment.authorize(tree.network.education, tree.issuer, 0, request)
            tree.values[agent] = {"x": torch.tensor([float(len(tree.values)+1), 1.])}
        book = scheduling.schedule(tree.parent["model_id"], 0, dict.fromkeys(keys, 2), start=1,
                                   batch=2, group_size=3, shard=prefix, prior=prior)
        if i == 0:  # A fully excluded page must carry zero sum but still reserve the skipped range.
            grants.clear()
        admitted_count += len(grants)
        layout = tree.forest.layout(book)
        prior.update({k: span[1] for k, span in layout["reserved"]["lanes"].items()})
        nodes = {}

        def publish(level, index, triple):
            total, result, _ = triple
            nodes[level, index] = result, tree.certify(slot(level, index, prefix), result), total

        for idx, group in enumerate(book["groups"]):
            local = {a: grants[a] for a in group if a in grants}
            publish(0, idx, tree.red.work(book, idx, local, lambda a: None))
        height = depth(len(book["groups"]))
        if height:
            assert height == 1
            publish(1, 0, tree.red.combine(len(book["groups"]), 1, 0, lambda l, j: nodes[l, j]))
        source = nodes[height, 0]
        total, result = tree.forest.page(book, grants, *source)
        bundles[prefix] = layout, result, tree.certify(result_slot(layout), result), total
    return SimpleNamespace(**locals())


def combine(tree, prefix, members):
    layout = tree.forest.branch(prefix, [bundle[0] for bundle in reversed(list(members.values()))])
    proof = tree.certify(plan_slot(prefix), layout)
    calls = []

    def fetch(key):
        calls.append(key)
        return members[key]

    total, row = tree.forest.combine(layout, proof, fetch)
    assert calls == sorted(members)
    vote = tree.certify(result_slot(layout), row)
    tree.forest.verify(layout, row, vote, total)
    return layout, row, vote, total


def test_seventeen_certified_pages_equal_flat_sum_with_exclusion(tree):
    data = pages(tree, full=True)
    under_zero = {k: v for k, v in data.bundles.items() if k.startswith("0")}
    top = {k: v for k, v in data.bundles.items() if not k.startswith("0")}
    top["0"] = combine(tree, "0", under_zero)
    plan, row, cert, total = combine(tree, "", top)
    assert len(top) == 16 and len(data.bundles) == 17 and plan["assigned"] == 77
    expected = sum(x["x"].double() for x in list(tree.values.values())[1:])
    assert torch.equal(total["x"], expected) and total["x"].dtype == torch.float64
    summary = row["summary"]
    assert summary["count"] == data.admitted_count == 76 and summary["groups"] == 32
    assert summary["windows"] == 304 and len(summary["lanes"]) == 24
    approved = scheduling.advance_summary(tree.parent, tree.network.education, summary, [0, 0], [0, 0])
    assert approved["tokens"] == 38912 and min(approved["cursors"].values()) == 0
    assert len(canonical_json([plan, row, cert])) < 16384
    with pytest.raises(ValueError):
        tree.auth.verify(tree.parent, *slot(depth(summary["groups"]), 0),
                         enrollment.digest(row), cert)


def test_wrong_ranges_missing_children_and_noncanonical_sums_fail(tree):
    data = pages(tree)
    left, right, last = data.bundles.values()
    branch = combine(tree, "0", {p["prefix"]: (p, r, c, t) for p, r, c, t in (left, right)})
    root = tree.forest.branch("", [branch[0], last[0]])
    proof = tree.certify(plan_slot(""), root)
    children = {"0": branch, "1": last}
    for bad in ([branch[0], branch[0]], [left[0], last[0]], [last[0]], [last[0]]*17, []):
        with pytest.raises(ValueError):
            tree.forest.branch("", bad)
    with pytest.raises(ValueError, match="missing"):
        tree.forest.combine(root, proof, {"0": branch}.get)
    with pytest.raises(ValueError):
        tree.forest.combine(root, proof, lambda _: branch)
    omitted = tree.forest.branch("", [branch[0]])
    with pytest.raises(ValueError):
        tree.forest.combine(omitted, proof, children.get)
    unexpected = deepcopy(last[0])
    unexpected["reserved"]["worker_ids"] = list(tree.values)
    with pytest.raises(ValueError, match="summary fields"):
        tree.forest.branch("", [branch[0], unexpected])
    altered = deepcopy(last[0])
    unused_lane = next(k for k in altered["prior"] if k not in altered["reserved"]["lanes"])
    altered["prior"][unused_lane] += 1
    with pytest.raises(ValueError, match="prior"):
        tree.forest.branch("", [branch[0], altered])
    for key in ("count", "windows", "stop_group", "epoch"):
        changed = deepcopy(last)
        changed[1]["summary"][key] += 1
        with pytest.raises(ValueError):
            tree.forest.combine(root, proof, {"0": branch, "1": changed}.get)
    changed = deepcopy(last)
    changed[2]["signatures"].pop()
    with pytest.raises(ValueError):
        tree.forest.combine(root, proof, {"0": branch, "1": changed}.get)
    for payload in (last[3]["x"].float(), last[3]["x"] + 1, torch.full((2,), float("nan")), torch.zeros(1)):
        with pytest.raises(ValueError):
            tree.forest.combine(root, proof, {"0": branch, "1": (*last[:3], {"x": payload})}.get)
    with pytest.raises(ValueError, match="incomplete"):
        tree.forest.page(data.book, data.grants, *data.nodes[0, 0])
    with pytest.raises(ValueError):
        tree.forest.page(data.book, data.grants, data.source[0], left[2], data.source[2])
    with pytest.raises(ValueError):
        tree.forest.page(data.book, {}, *data.source)
