"""Private rehearsal checks. Never start a conductor, a dashboard or a training process."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "ci"))
    import open_actor
    import run_parallel
    return open_actor, run_parallel


def observations(*, initial=2, extra=2, rounds=3):
    results = {}
    for i in range(-4, initial + extra):
        role = "train" if i >= 0 else "review"
        actor = dict(role=role, agent=f"agent-{i}", rounds=[])
        if role == "train":
            actor["stopped"] = True
        if i >= initial:
            actor.update(join_generation=1, inherited=dict(generation=1, model="v1", weight_hash="w1", received=42))
        for height in range(1+actor.get("join_generation", 0), rounds+1):
            count = initial + (extra if height > 1 else 0)
            summary = dict(groups=count, count=count, windows=count * 24)
            manifest = dict(generation=height, model_id=f"v{height}", weight_hash=f"w{height}", root=dict(summary=summary))
            row = dict(model=f"v{height}", weight_hash=f"w{height}", record={"manifest": manifest})
            if role == "train":
                row.update(contribution=f"c-{i}-{height}", work=f"w-{i}-{height}", prefix=str(i),
                           first_step_ns=100*height+i, last_step_ns=100*height+i+10)
            actor["rounds"].append(row)
        results[i] = actor
    return results


def test_rehearsal_accepts_growth_and_unchanged_population(harness):
    actor, _ = harness
    data = observations()
    rows = actor.verify_trial(data, 2, 3, 2)
    assert [r["members"] for r in rows] == [2, 4, 4]
    assert [r["overlapping_intervals"] for r in rows] == [2, 4, 4]
    assert [r["model"] for r in rows] == ["v1", "v2", "v3"]
    old = observations(extra=0, rounds=1)
    assert actor.verify_trial(old, 2, 1) == rows[:1]


@pytest.mark.parametrize("damage", ["early", "wrong_hash", "no_pull", "missing", "unstopped", "split", "serial"])
def test_growth_does_not_hide_incomplete_or_divergent_rounds(harness, damage):
    actor, _ = harness
    data = observations()
    late = data[2]
    if damage == "early":
        late["rounds"].insert(0, data[0]["rounds"][0])
    elif damage == "wrong_hash":
        late["inherited"]["weight_hash"] = "other"
    elif damage == "no_pull":
        late["inherited"]["received"] = 0
    elif damage == "missing":
        late["rounds"].pop()
    elif damage == "unstopped":
        late["stopped"] = False
    elif damage == "split":
        late["rounds"][0]["model"] = "other"
    elif damage == "serial":
        data[1]["rounds"][0].update(first_step_ns=110, last_step_ns=120)
    with pytest.raises(ValueError):
        actor.verify_trial(data, 2, 3, 2)


def test_late_actor_requires_empty_registry_and_verified_pull(harness, monkeypatch, tmp_path):
    actor, _ = harness
    learner, ch = Mock(), Mock()
    ch.registry.path = tmp_path / "empty.json"
    ch.transfer.received = 0
    active = dict(generation=1, model_id="v1", weight_hash="w1")
    ch.registry.checked_training_state.return_value = {"active": active}

    def pull(channel):
        assert channel.control is learner.control
        channel.transfer.received += 42
        return active

    monkeypatch.setattr(actor, "catch_up", pull)
    ch.registry.path.touch()
    with pytest.raises(ValueError, match="fresh"):
        actor.join_first(ch, learner)
    ch.registry.path.unlink()
    assert actor.join_first(ch, learner) == dict(generation=1, model="v1", weight_hash="w1", received=42)
    ch.check_consent.assert_called_once_with()
    ch.transfer.received = 0
    monkeypatch.setattr(actor, "catch_up", lambda channel: active)
    with pytest.raises(ValueError, match="verified"):
        actor.join_first(ch, learner)
    with pytest.raises(ValueError, match="seedless"):
        actor.actor(tmp_path, 0, "train", "pin", tmp_path, [], None, None, 2, 2, 1, open_joiners=1)


@pytest.mark.parametrize("joiners,rounds,bundle", [(-1, 2, True), (1, 0, True), (1, 1, True), (1, 2, False)])
def test_invalid_growth_rejected_before_setup(harness, joiners, rounds, bundle, tmp_path):
    _, host = harness
    with pytest.raises(ValueError, match="open-joiners"):
        host.run(tmp_path, None, None, 30000, 31000, 2, rounds, open_joiners=joiners,
                 open_bundle=tmp_path / "not-read" if bundle else None)


def test_founder_replays_v1_through_its_own_channel_before_provisioning(harness, monkeypatch, tmp_path):
    from velveteen import open_training, parallel_network
    _, host = harness
    founder = SimpleNamespace(path=tmp_path, port=37601, key=tmp_path / "agent")
    bridge, discover, channel = Mock(), Mock(), Mock()
    monkeypatch.setattr(host, "bridge", bridge)
    monkeypatch.setattr(parallel_network, "discover", discover)
    monkeypatch.setattr(open_training, "OpenChannel", channel)
    record = {"manifest": {"generation": 1}}
    channel.return_value.finalized.return_value = (record, [])
    registry = discover.return_value
    registry.replay.return_value = (None, record["manifest"])
    host.observe_open_first(founder, "pin")
    bridge.assert_called_once_with(founder.path, founder.port, sharded=True)
    channel.return_value.finalized.assert_called_once_with(registry.network.seed)
    registry.replay.assert_called_once_with([record])
    registry.install.assert_not_called()
    channel.return_value.transfer.close.assert_called_once_with()
    bridge.return_value.close.assert_called_once_with()
    registry.replay.return_value = (None, {"generation": 2})
    with pytest.raises(ValueError, match="first certified generation"):
        host.observe_open_first(founder, "pin")
