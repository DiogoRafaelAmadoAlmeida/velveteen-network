"""Offline schema 5 handover. Only index delivery, time and payload fetch are simulated."""
from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_continuous_education import lab
from test_enrollment import transitioned
from velveteen import authority, education, enrollment, parallel_network, parallel_window, scheduling
from velveteen.identity import create_identity
from velveteen.parallel_network import Channel
from velveteen.parallel_reduction import RULES

PURPOSE = ("reduce", "replacement")


class Clock:
    """Replay the same lease separately from each voter's observation point."""
    now = 0

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.now += seconds


class Index:
    """Keep the original signed envelopes. A reader can see a delayed subset."""
    def __init__(self, author, rows, clock):
        self.author, self.rows, self.clock = author, rows, clock
        self.visible_at = {}
        self.lose_reply = False

    def call(self, operation, **params):
        if operation == "list-generation-votes":
            key = params["parent_model_id"]
            return self.rows[key] if self.clock.now >= self.visible_at.get(key, 0) else []
        assert operation == "publish-generation-vote"
        vote = params["vote"]
        self.rows[vote["parent_model_id"]].append(dict(vote, author=self.author))
        if self.lose_reply:
            self.lose_reply = False
            raise TimeoutError("timed out after publication")


@pytest.fixture()
def drill(lab, tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(parallel_window, "time", clock)
    monkeypatch.setattr(parallel_network, "time", clock)
    network, issuer = transitioned(lab, tmp_path)
    parent = lab.active
    keys = {}
    for i in range(8):
        key = tmp_path / f"actor-{i}"
        keys[create_identity(key)["agent_id"]] = key
    reviewers, workers = list(keys)[:4], list(keys)[4:]
    charter = authority.proposal(network, parent, reviewers, rules=RULES)
    approvals = [authority.endorse(network, parent, charter, key) for key in lab.keys[:2]]
    auth = authority.Authority(network, charter, approvals, rules=RULES)
    grants = {a: enrollment.authorize(network.education, issuer, 0,
              enrollment.request(network.education, keys[a], 0)) for a in workers}
    book = scheduling.schedule(parent["model_id"], 0, dict.fromkeys(workers, 2), start=10,
                               lease_seconds=4, group_size=3, batch=2, reserve=1)
    first, second, lost = book["groups"][0]
    reserve, = book["reserve"]
    start, deadline = book["spec"]["start"], book["assignments"][lost]["deadline"]
    rows, participants = defaultdict(list), {}
    bindings = {a: f"author-{i}" for i, a in enumerate(keys)}
    for agent, key in keys.items():
        channel = object.__new__(Channel)
        channel.auth, channel.network, channel.agent, channel.key = auth, network, agent, key
        channel.client, channel.bindings = Index(bindings[agent], rows, clock), bindings
        channel.timeout, channel.completed = 0, None
        channel.reads = channel.writes = channel.control_bytes = 0
        participants[agent] = channel
    left, right = (participants[a] for a in auth.panel(parent, *PURPOSE))
    observer = participants[first]
    votes = rows[observer.address(parent["model_id"], *PURPOSE)]

    def submit(agent, window=book, marker="fixture"):
        # Channel.send signs the assignment and reference together. Deliberately
        # bypass the sender's clock so late delivery must be rejected by the receiver.
        plan = scheduling.lesson(window, parent, agent, network.education, grants[agent])
        source = education.provenance(plan)
        task = window["assignments"][agent]
        config = dict(steps=task["steps"], batch_size=task["batch"], learning_rate=5e-5,
                      grad_clip=.5, gradient_accumulation=1)
        manifest = dict(agent_id=agent, parent_checkpoint_id=parent["model_id"], tokenizer_id=parent["tokenizer_id"],
                        training_config=config, local_steps=task["steps"],
                        training_tokens=plan["windows"] * parent["architecture"]["context_length"],
                        dataset_id=source["dataset_id"], dataset_manifest_hash=enrollment.digest(source)[7:],
                        dataset_source=source["source"], dataset_license=source["license"],
                        delta_sha256=enrollment.digest(marker)[7:], delta_bytes=1)
        offer = dict(manifest=manifest, reference=dict(sha256=manifest["delta_sha256"], bytes=1))
        participants[agent].send(offer, "submission", parent["model_id"], agent)
        return offer

    def address(agent):
        return observer.address("submission", parent["model_id"], agent)

    def replace(channel, now):
        clock.now = now
        return parallel_window.replace_expired(channel, parent, book, grants)

    return SimpleNamespace(**locals())


def certify(d):
    # Both reviewers see the second receipt just before expiry, and see an
    # identical first receipt twice. The first voter's write loses its reply.
    expected = {a: enrollment.digest(d.submit(a)) for a in (d.first, d.second)}
    records = d.rows[d.address(d.first)]
    records.append(deepcopy(records[0]))
    for voter in (d.left, d.right):
        voter.client.visible_at[d.address(d.second)] = d.deadline-1
    d.left.client.lose_reply = True
    with pytest.raises(TimeoutError):
        d.replace(d.left, d.start-1)
    assert len(d.votes) == 1 and d.left.completed is None
    d.votes.append(deepcopy(d.votes[0]))
    with pytest.raises(TimeoutError):
        d.replace(d.observer, d.deadline)
    assert d.observer.completed is None
    updated, proof = d.replace(d.right, d.start)
    decision = dict(window=d.book["window"], events=updated["events"], received=expected)
    d.auth.verify(d.parent, *PURPOSE, enrollment.digest(decision), proof)
    assert len(proof["signatures"]) == 2 and d.right.completed == expected
    assert len(d.votes) == 3  # Two distinct signatures and one duplicate delivery.
    assert updated == scheduling.reassign(d.book, d.deadline, list(expected), [d.reserve])
    assert not d.book["events"] and d.lost not in updated["assignments"]
    return updated, proof


def test_confirmed_handover_survives_voter_retry_after_timeout(drill):
    d = drill
    updated, proof = certify(d)
    for channel in (d.left, d.observer, d.right):
        assert d.replace(channel, d.deadline+1) == (updated, proof)
        assert channel.completed == d.right.completed
    assert len(d.votes) == 3
    task = updated["assignments"][d.reserve]
    assert task["id"] == d.book["assignments"][d.lost]["id"] and task["attempt"] == 1


def test_late_voter_does_not_certify_an_unobserved_empty_window(drill):
    d = drill
    d.submit(d.first)
    with pytest.raises(TimeoutError):
        d.replace(d.left, d.deadline)
    assert not d.votes and d.left.completed is None


def test_slow_initial_scan_crossing_deadline_casts_no_vote(drill):
    d = drill
    d.submit(d.first)
    addresses = {d.address(a) for a in d.book["assignments"]}
    read = d.left.client.call

    def delayed(operation, **params):
        result = read(operation, **params)
        if operation == "list-generation-votes" and params["parent_model_id"] in addresses:
            d.clock.now = d.deadline
        return result

    d.left.client.call = delayed
    with pytest.raises(TimeoutError):
        d.replace(d.left, d.start)
    assert not d.votes and d.left.completed is None


def test_conflicting_views_cannot_reach_quorum_or_change_a_vote(drill):
    d = drill
    d.submit(d.first)
    d.submit(d.second)
    d.right.client.visible_at[d.address(d.second)] = d.deadline
    for channel in (d.left, d.right):
        with pytest.raises(TimeoutError):
            d.replace(channel, d.start)
    assert len(d.votes) == 2
    assert d.observer.certified(d.parent, *PURPOSE) is None
    assert d.left.completed is d.right.completed is None
    with pytest.raises(ValueError, match="different committee"):
        d.right.decide(d.parent, *PURPOSE, {"window": d.book["window"], "events": [], "received": {}})
    assert len(d.votes) == 2 and not d.book["events"]


def test_conflicting_signed_submissions_stop_before_voting(drill):
    d = drill
    d.submit(d.first)
    d.submit(d.first, marker="conflicting")
    with pytest.raises(ValueError, match="conflicting control"):
        d.replace(d.left, d.start)
    assert not d.votes and d.left.completed is None


def test_signed_submission_for_a_different_window_does_not_count(drill):
    d = drill
    previous = scheduling.schedule(**{**d.book["spec"], "start": d.start-1})
    d.submit(d.first, previous)
    with pytest.raises(ValueError, match="dataset or assignment"):
        d.replace(d.left, d.start)
    assert not d.votes and d.left.completed is None


def test_only_certified_original_and_current_replacement_reach_payload_fetch(drill):
    d = drill
    updated, _ = certify(d)
    reviewer = d.right

    class PayloadRequested(Exception):
        pass

    reviewer.transfer = SimpleNamespace(fetch=Mock(side_effect=PayloadRequested))

    def receive(a):
        return reviewer.receive_leaf(d.parent, updated, d.grants[a], a)

    d.clock.now = d.deadline+1
    with pytest.raises(PayloadRequested):
        receive(d.first)
    d.submit(d.lost)
    with pytest.raises(ValueError, match="no current assignment"):
        receive(d.lost)
    # A new view containing only a changed signed offer cannot replace the
    # exact offer digest attested at the original deadline.
    d.rows[d.address(d.first)].clear()
    d.submit(d.first, marker="changed")
    with pytest.raises(ValueError, match="conflicting late"):
        receive(d.first)
    d.submit(d.reserve, updated)
    with pytest.raises(PayloadRequested):
        receive(d.reserve)
    d.clock.now = updated["assignments"][d.reserve]["deadline"]
    with pytest.raises(ValueError, match="stale"):
        receive(d.reserve)
    assert reviewer.transfer.fetch.call_count == 2


@pytest.mark.parametrize("fault", ["wrong_window", "wrong_replay", "bad_digest", "premature"])
def test_quorum_cannot_override_local_window_replay(drill, fault):
    d = drill
    receipts = {a: enrollment.digest(d.submit(a)) for a in (d.first, d.second)}
    updated = scheduling.reassign(d.book, d.deadline, list(receipts), [d.reserve])
    decision = dict(window=d.book["window"], received=receipts, events=updated["events"])
    if fault == "wrong_window":
        decision["window"] = enrollment.digest("different window")
    if fault == "wrong_replay":
        decision["events"] = []
    if fault == "bad_digest":
        decision["received"][d.first] = "not-a-digest"
    for channel in (d.left, d.right):
        channel.decide(d.parent, *PURPOSE, decision)
    assert d.observer.certified(d.parent, *PURPOSE) is not None
    with pytest.raises(ValueError, match="handover"):
        d.replace(d.observer, d.deadline - int(fault == "premature"))
    assert d.observer.completed is None
