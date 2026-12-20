"""Isolated signed selection, local CPU training and dashboard integration."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time

import pytest
import torch

from test_evolution import lab, local_service, pause_second_round
from test_pilot_chat import chat
from test_server_streaming import _request
from velveteen import enrollment as en, evolution, expert_bank, expert_exchange, experts, pacing
from velveteen.config import ModelConfig


def learner(lab, name="left"):
    return evolution.Evolution(lab.root / name / "line", lab.seed, lab.root / name / "key",
                               lab.root / "train", [lab.root / "holdout"], experts=True)


def train(head, cancel, monkeypatch, seed=135):
    monkeypatch.setattr(expert_bank.secrets, "randbelow", lambda n: seed)
    return head.experts.learn(None, 10, cancel)


def test_real_solo_expert_keeps_dense_checkpoint_and_sampler_intact(lab, monkeypatch):
    legacy = lab.head()
    old = legacy.read()
    files = [legacy.path, legacy.anchor, legacy.identity, *lab.seed.rglob("*.safetensors")]
    original = [p.read_bytes() for p in files]
    head = learner(lab)
    active = head.read()["active"]
    bank = head.experts
    assert not bank.root.exists()
    torch.set_num_threads(1)
    rng = torch.get_rng_state().clone()
    weights, evidence = train(head, lab.cancel, monkeypatch)
    assert torch.equal(torch.get_rng_state(), rng)
    assert evidence["tokens"] == 10 * experts.BATCH_SIZE * active["architecture"]["context_length"]
    assert evidence["provenance"]["dataset_id"] == head.settings["training"]
    snapshot = bank.snapshot(active)
    assert len(snapshot.members) == 1 and snapshot.revision and not snapshot.damaged
    assert snapshot.members[0]["agent"] == head.agent and snapshot.members[0]["slot"] == 0
    assert all(torch.equal(v, snapshot.tensors[0][k]) for k, v in weights.items())
    model, tokenizer = expert_bank._decoder(active, lab.seed)
    tests = head.material()[1]
    dense = evolution._scores(model, tokenizer, tests, lab.cancel)
    mixed = evolution._scores(experts.attach(model, snapshot.tensors), tokenizer, tests, lab.cancel)
    assert mixed == snapshot.scores and evolution._improves(dense, mixed)
    assert head.read() == old and lab.head().read() == old
    assert [p.read_bytes() for p in files] == original
    snapshot.tensors[0]["up"].zero_()
    assert torch.equal(bank.snapshot(active).tensors[0]["up"], weights["up"])
    assert learner(lab).experts.snapshot(active).revision == snapshot.revision
    assert not bank.snapshot(dict(active, checkpoint_id=en.digest("changed"))).members


@pytest.mark.parametrize("damage", ["signature", "shard", "truncation", "anchor", "missing", "link"])
def test_damage_falls_back_to_verified_decoder_and_blocks_new_writes(lab, monkeypatch, damage):
    head = learner(lab)
    train(head, lab.cancel, monkeypatch)
    active, bank = head.read()["active"], head.experts
    file = next(bank.root.glob("*.safetensors"))
    with local_service(head) as (server, service):
        selected = server.runtime
        assert selected.model.experts is not None
        if damage == "signature":
            trail = json.loads(bank.path.read_bytes())
            trail[0]["body"]["scores"][0] -= .01
            bank.path.write_text(json.dumps(trail))
        elif damage == "truncation":
            bank.path.write_text("[]")
        elif damage == "shard":
            file.write_bytes(file.read_bytes()[:-1])
        elif damage == "anchor":
            bank.anchor.rename(bank.anchor.with_suffix(".missing"))
        elif damage == "missing":
            bank.root.rename(bank.root.with_name("saved"))
        else:
            other = file.rename(file.with_suffix(".other"))
            file.symlink_to(other)
        assert bank.snapshot(active).damaged and learner(lab).experts.snapshot(active).damaged
        assert server.runtime is not selected and server.runtime.model.experts is None
        assert service.status()["experts"]["damaged"]
        assert _request(server.server_port, "/api/training", {"confirm_train": True, "confirm_experts": True})[0] == 409
        assert chat(server, active) == chat(server, active, stream=True)
        assert "expert_revision" not in server.runtime.metadata


def test_initial_empty_anchor_recovers_and_stop_never_selects(lab, monkeypatch):
    head = learner(lab)
    bank = head.experts
    bank.root.mkdir()
    bank.anchor.write_text(json.dumps(dict(count=0, digest=bank.origin)))
    lab.cancel.set()
    with pytest.raises(InterruptedError):
        train(head, lab.cancel, monkeypatch)
    assert not bank.path.exists()
    lab.cancel.clear()
    train(head, lab.cancel, monkeypatch)
    assert not bank.snapshot(head.read()["active"]).damaged
    assert json.loads(bank.anchor.read_text())["count"] == 1


def test_dense_requalification_and_rollback_restore_matching_experts(lab, monkeypatch):
    head = learner(lab)
    original = head.read()["active"]
    train(head, lab.cancel, monkeypatch)
    first = head.experts.snapshot(original)
    higher = head.train(5, 1, lab.cancel)
    assert higher and higher["generation"] == 1
    carried = head.experts.snapshot(higher)
    assert carried.revision != first.revision and not carried.damaged
    if carried.revision:
        assert evolution._improves(first.scores, carried.scores)
    assert head.rollback() == original
    assert learner(lab).experts.snapshot(original).revision == first.revision
    assert head.read()["history"][-1]["body"]["action"] == "rollback"
    # Same parent and same weight hash can be retried under a new checkpoint ID.
    replay = head.train(5, 1, lab.cancel)
    assert replay and not learner(lab).experts.snapshot(replay).damaged


def offer(head, agent, number, delay=0):
    stamp = datetime.now(timezone.utc) + timedelta(seconds=delay)
    manifest = dict(agent_id=agent, contribution_id=en.digest([agent, number]),
                    created_utc=stamp.isoformat(), parent_checkpoint_id=expert_exchange.address(head.seed),
                    tokenizer_id=head.seed["tokenizer_id"], dataset_id=head.settings["training"])
    weights = experts.template(ModelConfig.from_dict(head.seed["architecture"]))
    weights["gate_bias"].fill_(number * .01)
    return manifest, weights


def test_more_authors_compete_under_bounded_capacity_and_replay_survives_restart(lab, monkeypatch):
    # Script only the evaluation numbers to exercise admission and capacity independently of training noise.
    head = learner(lab)
    active = head.read()["active"]

    def evaluate(model, tokenizer, tests, tensors, cancel):
        return [10 - sum(float(t["gate_bias"]) for t in tensors)]

    monkeypatch.setattr(expert_bank, "_evaluate", evaluate)
    for i in range(1, 11):
        incoming = offer(head, en.digest(["peer", i]), i)
        assert head.experts.include(incoming, lab.cancel)
        summary = head.experts.summary(active)
        assert summary["peers"] == min(i, experts.MAX_EXPERTS)
        assert summary["top_k"] == min(i, 2)
        assert not learner(lab).experts.include(incoming, lab.cancel)
    current = head.experts.snapshot(active)
    assert len(current.members) == len({m["agent"] for m in current.members}) == 8
    author = incoming[0]["agent_id"]
    assert head.experts.include(offer(head, author, 12, 1), lab.cancel)
    assert not head.experts.include(offer(head, author, 14, -5), lab.cancel)
    assert sum(m["agent"] == author for m in head.experts.snapshot(active).members) == 1
    with pytest.raises(ValueError, match="ineligible"):
        head.experts.include(offer(head, author, 15, -86410), lab.cancel)
    with pytest.raises(ValueError, match="ineligible"):
        head.experts.include(offer(head, head.agent, 15), lab.cancel)
    assert head.read()["active"] == active


def test_individual_and_routed_results_are_both_checked(lab, monkeypatch):
    head = learner(lab)
    active = head.read()["active"]
    scores = iter([5, 4, 5, 6, 5, 4.5, 4.1])
    monkeypatch.setattr(expert_bank, "_evaluate", lambda *args: [next(scores)])
    assert head.experts.include(offer(head, en.digest("one"), 1), lab.cancel)
    original = head.experts.snapshot(active).revision
    assert not head.experts.include(offer(head, en.digest("two"), 2), lab.cancel)
    assert not head.experts.include(offer(head, en.digest("three"), 3), lab.cancel)
    assert head.experts.snapshot(active).revision == original


def test_dashboard_requires_fresh_consent_and_chat_tracks_expert_only_change(lab, monkeypatch):
    head = learner(lab)
    pacer = pacing.AdaptivePacer(sample=pacing.ResourceSample)
    monkeypatch.setattr(pacing, "AdaptivePacer", lambda: pacer)
    active = head.read()["active"]
    monkeypatch.setattr(head, "train", lambda *args, **kwargs: None)
    ready = pause_second_round(head, monkeypatch)
    monkeypatch.setattr(expert_bank.secrets, "randbelow", lambda n: 135)
    with local_service(head) as (server, service):
        original = server.runtime
        assert not original.model.experts
        for consent in (None, 1, "true", False):
            assert _request(server.server_port, "/api/training",
                            dict(confirm_train=True, confirm_experts=consent))[0] == 400
        assert not head.experts.path.exists()
        status, _, body = _request(server.server_port, "/api/training", dict(confirm_train=True, confirm_experts=True))
        assert status == 202
        assert ready.wait(45), service.status()
        assert service.status()["job"]["phase"] == "training"
        assert _request(server.server_port, "/api/training/stop", {"job_id": json.loads(body)["id"]})[0] == 202
        deadline = time.monotonic() + 5
        while service.status()["job"]["status"] != "cancelled":
            assert time.monotonic() < deadline, service.status()
            time.sleep(.025)
        selected = server.runtime
        assert selected is not original and selected.model.experts is not None and original.model.experts is None
        assert chat(server, active) == chat(server, active, stream=True)
        assert service.status()["experts"]["revision"] == selected.metadata["expert_revision"]
        options = dict(message="Harbour", request_id="expert-revision", max_new_tokens=4, seed=7)
        status, _, reply = _request(server.server_port, "/api/chat", options)
        assert status == 200 and json.loads(reply)["expert_revision"] == selected.metadata["expert_revision"]
        status, _, body = _request(server.server_port, "/api/chat", options, "text/event-stream")
        assert status == 200
        frames = body.decode().strip().split("\n\n")
        for frame in (frames[0], frames[-1]):
            assert json.loads(frame.split("data: ", 1)[1])["expert_revision"] == selected.metadata["expert_revision"]
        assert head.read()["active"] == active
