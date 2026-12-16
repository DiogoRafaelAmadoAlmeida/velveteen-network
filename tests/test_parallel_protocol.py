"""Private temporary artifacts only. These tests are not network acceptance results."""
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from test_continuous_education import lab
from test_enrollment import transitioned
from velveteen import authority, enrollment, scheduling
from velveteen.checkpoint_sync import CHUNK_BYTES
from velveteen.generations import ActiveModelRegistry
from velveteen.identity import create_identity
from velveteen.parallel_reduction import Reduction, RULES, children, depth, slot, verify_manifest
from velveteen.parallel_registry import ParallelRegistry
from velveteen.parallel_transfer import ParallelTransfer, PAYLOAD


def test_resume_and_verify_reduction_chunks(lab, tmp_path, monkeypatch):
    sender = ParallelTransfer(lab.registry, lab.policy, tmp_path/"send")
    receiver = ParallelTransfer(lab.registry, lab.policy, tmp_path/"receive")
    file = tmp_path/"sum"
    file.write_bytes(b"a"*CHUNK_BYTES+b"b"*4)
    reference = sender.offer(file, {"allowed"})
    target = reference["id"]
    event = {"message": {"request_id": "a"*32, "model_id": target, "kind": "inventory", "payload": ""}}
    sender.authorized.add("other")
    sender.handle(dict(event, from_agent="other"))
    assert sender.requests.empty()
    sender.handle(dict(event, from_agent="allowed"))
    assert sender.requests.qsize() == 1
    calls = []

    def pull(client, peer, model, kind, payload=""):
        if kind == "inventory":
            return json.dumps(sender.served[model]["inventory"])
        name, i = json.loads(payload)
        assert name == PAYLOAD
        calls.append(i)
        if len(calls) == 2:
            raise TimeoutError
        data = file.read_bytes()[i*CHUNK_BYTES:(i+1)*CHUNK_BYTES]
        return base64.b64encode(data).decode()

    monkeypatch.setattr(receiver, "_pull", pull)
    with pytest.raises(TimeoutError):
        receiver.fetch(None, "first", reference)
    received = receiver.fetch(None, "second", reference)
    assert calls == [0, 1, 1] and received.read_bytes() == file.read_bytes()
    received.write_bytes(b"corrupt")
    assert receiver.fetch(None, "third", reference).read_bytes() == file.read_bytes()
    with pytest.raises(ValueError):
        receiver.fetch(None, "third", {**reference, "sha256": "0"*64})
    for i in range(sender.retention):
        extra = tmp_path/f"other-sum-{i}"
        extra.write_bytes(bytes([i]))
        sender.offer(extra, {"allowed"})
    assert target not in sender.served and target not in sender.permissions
    assert len(sender.permissions) == sender.retention


def test_disjoint_groups_signed_sums_and_legacy_isolation(lab, tmp_path, monkeypatch):
    network, issuer = transitioned(lab, tmp_path)
    keys = {}
    for i in range(4):
        path = tmp_path/f"reviewer-{i}"
        keys[create_identity(path)["agent_id"]] = path
    charter = authority.proposal(network, lab.active, keys, rules=RULES)
    votes = [authority.endorse(network, lab.active, charter, k) for k in lab.keys[:2]]
    registry = ParallelRegistry(tmp_path/"committee.json", network, charter, votes)
    auth, parent = registry.install(lab.seed, [])
    with pytest.raises(ValueError):
        ActiveModelRegistry(registry.path).read()
    with pytest.raises(ValueError):
        ParallelRegistry(lab.registry.path, network, charter, votes).install(lab.seed, [])
    agents, grants = [], {}
    for i in range(19):
        key = tmp_path/f"participant-{i}"
        agent = create_identity(key)["agent_id"]
        agents.append(agent)
        grants[agent] = enrollment.authorize(network.education, issuer, 0,
            enrollment.request(network.education, key, 0))
    book = scheduling.schedule(parent["model_id"], 0, dict.fromkeys(agents, 2), start=0, group_size=3)
    # Isolate the authenticated arithmetic. The live experiment supplies verified tensor bundles.
    red = object.__new__(Reduction)
    red.state, red.auth, red.network, red.parent = {"x": torch.zeros(1)}, auth, network, parent
    monkeypatch.setattr(red, "leaf", lambda p, a, b, l: ({"x": torch.tensor([float(agents.index(a))])}, {"agent": a}))
    nodes = {}
    def certify(level, idx, computation):
        total, result, _ = computation
        purpose = slot(level, idx)
        value = enrollment.digest(result)
        signatures = [auth.vote(parent, *purpose, value, keys[k]) for k in auth.panel(parent, *purpose)]
        nodes[level, idx] = result, auth.certify(parent, *purpose, value, signatures), total

    for idx, group in enumerate(book["groups"]):
        certify(0, idx, red.work(book, idx, {a: grants[a] for a in group}, lambda a: None))
    groups = len(book["groups"])
    with pytest.raises(ValueError):
        red.work(book, 0, grants, lambda a: None)
    with pytest.raises(ValueError):
        red.combine(groups, 1, 0, lambda l, i: nodes[0, 0])
    nodes[0, 0][2]["x"].add_(1)
    with pytest.raises(ValueError, match="changed"):
        red.combine(groups, 1, 0, lambda l, i: nodes[l, i])
    nodes[0, 0][2]["x"].sub_(1)
    for level in range(1, depth(groups)+1):
        for i in range((groups+3**level-1)//3**level):
            certify(level, i, red.combine(groups, level, i, lambda l, j: nodes[l,j]))
    root, proof, total = nodes[depth(groups),0]
    assert root["summary"]["count"] == len(agents) and total["x"].item() == sum(range(len(agents)))
    assert depth(1_000_000) == 13 and list(children(7, 2, 0)) == [0, 1, 2]
    with pytest.raises(ValueError):
        red.verify_node(root, proof, depth(groups), 1)
    from velveteen.synchronization import _model_id
    manifest = {k: parent[k] for k in ("architecture", "tokenizer_id", "version", "weight_hash")}
    manifest.update(parent_model_id=parent["model_id"], protocol=5, generation=1, policy=auth.policy,
                    education=scheduling.advance_summary(parent, network.education, root["summary"], [0,0], [0,0]),
                    losses=[dict(dataset_id=d, parent_loss=3., candidate_loss=2.9) for d in network.evaluation_datasets],
                    root=root)
    manifest["model_id"] = _model_id(manifest)
    verify_manifest(auth, parent, manifest, proof)
    bad = {**manifest, "education": {**manifest["education"], "tokens": 1}}
    with pytest.raises(ValueError, match="educational"):
        verify_manifest(auth, parent, bad, proof)
    value = enrollment.digest(manifest)
    votes = [auth.vote(parent, "final", 0, value, keys[k]) for k in auth.panel(parent, "final", 0)[:3]]
    row = dict(manifest=manifest, root_certificate=proof, certificate=auth.certify(parent, "final", 0, value, votes))
    assert registry.install(lab.seed, [row])[1]["generation"] == 1
    with pytest.raises(ValueError, match="truncated"):
        registry.install(lab.seed, [])
    with pytest.raises(ValueError):
        registry.install(lab.seed, [{**row, "manifest": bad}])
    assert registry.checked_training_state()["active"]["generation"] == 1
    with pytest.raises(ValueError):
        registry.rollback(manifest["model_id"])
    assert registry.rollback(parent["model_id"])["generation"] == 0
    assert registry.selected_tip(registry.read())["generation"] == 0
    assert len(registry.read()["history"]) == 1
    with pytest.raises(ValueError, match="resynchronize"):
        registry.checked_training_state()
    with pytest.raises(ValueError, match="truncated"):
        registry.install(lab.seed, [])
    assert registry.install(lab.seed, [row])[1]["generation"] == 1
    assert registry.recover_corrupt_model("different")["generation"] == 1
    assert registry.recover_corrupt_model(registry.read()["active"]["checkpoint_id"])["generation"] == 0
    assert registry.install(lab.seed, [row])[1]["generation"] == 1
    interrupted = registry.read()
    interrupted["history"][0]["certificate"]["signatures"].pop()
    registry._write(interrupted)
    with pytest.raises(ValueError):
        registry.checked_training_state()
