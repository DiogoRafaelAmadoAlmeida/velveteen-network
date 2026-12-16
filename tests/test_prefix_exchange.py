"""Offline scripted zome responses, real enrollment, signed mailboxes, proofs and Safetensors."""
import base64
from collections import defaultdict
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from test_continuous_education import lab
from test_parallel_handover import Clock, Index
from test_prefix_reduction import tree, pages, combine
from velveteen import parallel_network
from velveteen.checkpoint_sync import CHUNK_BYTES
from velveteen.parallel_network import Channel
from velveteen.parallel_transfer import ParallelTransfer, PAYLOAD
from velveteen.prefix_exchange import DOMAIN, PrefixExchange
from velveteen.prefix_reduction import plan_slot, result_slot


@pytest.fixture
def exchange(tree, lab, tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(parallel_network, "time", clock)
    rows, nodes, pulls = defaultdict(list), {}, []
    bindings = {a: f"author-{i}" for i, a in enumerate(tree.reviewers)}
    for i, (agent, key) in enumerate(tree.reviewers.items()):
        ch = object.__new__(Channel)
        ch.agent, ch.key, ch.auth, ch.network = agent, key, tree.auth, tree.network
        ch.bindings, ch.client = bindings, Index(bindings[agent], rows, clock)
        ch.reads = ch.writes = ch.control_bytes = 0
        ch.timeout = 9
        ch.transfer = ParallelTransfer(lab.registry, tree.network, tmp_path / f"cache-{i}")
        nodes[agent] = PrefixExchange(ch, tree.forest)

    by_author = {bindings[a]: ex.channel.transfer for a, ex in nodes.items()}

    def scripted_pull(client, remote, target, kind, payload=""):
        # Simulate the zome's authenticated sender. Only its response bytes cross the fixture.
        sender = by_author[remote]
        assert client.author in sender.permissions[target]
        pulls.append((client.author, remote, target, kind))
        if kind == "inventory":
            return json.dumps(sender.served[target]["inventory"])
        name, i = json.loads(payload)
        assert kind == "chunk_request" and name == PAYLOAD
        data = sender.served[target]["paths"][name].read_bytes()
        return base64.b64encode(data[i*CHUNK_BYTES:(i+1)*CHUNK_BYTES]).decode()
    for transfer in by_author.values():
        monkeypatch.setattr(transfer, "_pull", scripted_pull)

    left, right, last = pages(tree).bundles.values()
    branch = combine(tree, "0", {p["prefix"]: (p, r, c, t) for p, r, c, t in (left, right)})
    root = tree.forest.branch("", [branch[0], last[0]])
    proof = tree.certify(plan_slot(""), root)
    children = {"0": branch, "1": last}

    def panel(plan):
        return tree.auth.panel(tree.parent, *result_slot(plan))
    observer = nodes[panel(root)[0]]

    def publish(k, n=0):
        plan, row, cert, values = children[k]
        auth = tree.certify(plan_slot(k), plan)
        provider = nodes[panel(plan)[n]]
        path = tmp_path / f"child-{k}-{n}.safetensors"
        save_file(values, str(path))
        provider.publish(plan, auth, row, cert, path)
        return provider
    return SimpleNamespace(**locals())


def test_delayed_child_replay_and_cross_page_sum(exchange):
    d = exchange
    # Force a different provider even if the random panels overlap.
    index = int(d.panel(d.branch[0])[0] == d.observer.channel.agent)
    d.publish("0", index)
    with pytest.raises(TimeoutError):
        d.observer.combine(d.root, d.proof)
    d.publish("1")
    other = d.observer.channel
    address = other.address(DOMAIN, d.tree.parent["model_id"], "1")
    # Hide one certified child for a read and duplicate its original authored envelope.
    other.client.visible_at[address] = d.clock.now + 3
    d.rows[address] *= 2
    total, row = d.observer.combine(d.root, d.proof)
    assert d.clock.now >= 12 and row["summary"]["count"] == 6
    assert torch.equal(total["x"], d.branch[-1]["x"] + d.last[-1]["x"])
    assert all(len(entry["envelope_json"].encode()) <= 16384 for rows in d.rows.values() for entry in rows)
    # A provider from the other slot may also be the receiver. Ensure a remote source is used.
    d.publish("0", 1 - index)
    d.publish("1", 1)
    reader = d.nodes[d.panel(d.root)[1]]
    assert torch.equal(reader.combine(d.root, d.proof)[0]["x"], total["x"])
    assert {e[3] for e in d.pulls} == {"inventory", "chunk_request"}


def test_wrong_quorum_and_unauthorized_provider_cannot_trigger_pull(exchange):
    d = exchange
    plan, row, cert, values = d.last
    proof = d.tree.certify(plan_slot("1"), plan)
    outsider = next(ex for a, ex in d.nodes.items() if a not in d.panel(plan))
    with pytest.raises(ValueError, match="child reviewer"):
        outsider.publish(plan, proof, row, cert, d.tmp_path / "does-not-exist")
    with pytest.raises(ValueError, match="parent reviewer"):
        next(ex for a, ex in d.nodes.items() if a not in d.panel(d.root)).combine(d.root, d.proof)
    bad = deepcopy(d.proof)
    bad["signatures"].pop()
    with pytest.raises(ValueError, match="quorum"):
        d.observer.combine(d.root, bad)
    assert not d.pulls and not d.rows


def test_invalid_child_proof_rejected_before_fetch_and_other_provider_recovers(exchange):
    d = exchange
    plan, row, cert, values = d.branch
    proof = d.tree.certify(plan_slot("0"), plan)
    broken = deepcopy(cert)
    broken["signatures"].pop()
    provider = d.nodes[d.panel(plan)[0]].channel
    provider.send(dict(layout=plan, layout_proof=proof, result=row, proof=broken,
                       reference={"id": "invalid"}), DOMAIN, d.tree.parent["model_id"], "0")
    with pytest.raises(TimeoutError):
        d.observer.combine(d.root, d.proof)
    assert not d.pulls
    d.publish("0", 1)
    d.publish("1")
    assert d.observer.combine(d.root, d.proof)[1]["summary"]["count"] == 6
