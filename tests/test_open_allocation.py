"""Simulated Holochain delivery. Proposals, profile bindings, grants and reviewer ballots are genuine."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace

import pytest

from test_open_admission import setup_network
from test_parallel_handover import Clock, Index
from velveteen import authority, coordination, enrollment, open_training, parallel_network, scheduling
from velveteen.open_registry import OPEN_RULES, OpenRegistry
from velveteen.open_training import Allocation, OpenChannel, PLAN
from velveteen.prefix_reduction import plan_slot
from velveteen.synchronization import SyncPolicy


class Conductor(Index):
    """Provide one agent's sharded views plus the signed-vote index. Reject global lookups."""

    def __init__(self, client, rows, clock, address):
        super().__init__(client.local_agent_pubkey(), rows, clock)
        self.client, self.address = client, address
        self.votes_read, self.profile_batches, self.pages_read = [], [], []
        self.sweep = 0
        self.empty, self.partial = set(), set()

    def local_agent_pubkey(self):
        return self.author

    def call(self, operation, **options):
        if operation == "publish-generation-vote":
            return super().call(operation, **options)
        if operation == "list-generation-votes":
            self.votes_read.append(options["parent_model_id"])
            return list(super().call(operation, **options))
        if operation == "profiles-by-id":
            batch = options["agent_ids"]
            assert 0 < len(batch) <= 16
            self.profile_batches.append(batch)
            return self.client.call(operation, **options)
        assert operation == "discovery-page-v1" and options["address"] == self.address
        self.pages_read.append(options["prefix"])
        result = self.client.call(operation, **options)
        if options["prefix"] == "0":
            self.sweep += 1
        if self.sweep in self.empty:
            result.update(rows=[], links=0, split=False, missing=0)
        elif self.sweep in self.partial and options["prefix"] == "f":
            result.update(links=result["links"] + 1, missing=1)
        return result


@pytest.fixture
def lab_network(tmp_path, monkeypatch):
    net = setup_network(tmp_path)
    parent, policy = net.parent, net.policy
    raw = json.loads((Path(__file__).resolve().parents[1] /
                      "evidence/continuous-education-v1/network.json").read_text())["policy"]
    enrolled = SyncPolicy.parse(dict(raw, schema=4, members=policy["validators"], education_policy=policy))
    charter = authority.proposal(enrolled, parent, net.ring, rules=OPEN_RULES)
    approvals = [authority.endorse(enrolled, parent, charter, net.keys[v]) for v in policy["validators"]]
    clock, rows = Clock(), defaultdict(list)
    monkeypatch.setattr(open_training, "time", clock)
    # Only shorten the wait between checks. Each of four independent reviewers
    # verifies the actual proposal and waits for the selected panel's ballots.
    monkeypatch.setattr(parallel_network, "time", SimpleNamespace(
        monotonic=time.monotonic, sleep=lambda _: time.sleep(.002)))
    address = scheduling._offer_address(parent, policy)

    with ExitStack() as cleanup:
        def actor(agent, *, timeout=0):
            client = Conductor(net.clients[agent], rows, clock, address)
            path = tmp_path / "nodes" / agent[7:] / "registry.json"
            channel = OpenChannel(client, net.keys[agent], OpenRegistry(path, enrolled, charter, approvals),
                                  timeout=timeout)
            cleanup.callback(channel.transfer.close)
            return Allocation(channel, parent)

        def applicant(*, available=True):
            agent = net.member()
            assert net.poll(agent) is None
            for issuer in net.ring[:3]:
                assert coordination.grant(net.clients[issuer], policy, net.keys[issuer], 0, agent)
            proof = net.poll(agent)
            enrollment.verify(policy, agent, 0, proof)
            if available:
                assert publish(agent, proof)
            return agent, proof

        def publish(agent, proof):
            return scheduling.publish_offer(net.clients[agent], parent, policy, net.keys[agent], proof,
                                            2, control=Event())

        reviewers = {agent: actor(agent) for agent in net.ring}
        proposer = reviewers[next(iter(reviewers.values())).proposer]
        yield SimpleNamespace(parent=parent, policy=policy, reviewers=reviewers, proposer=proposer,
                              actor=actor, applicant=applicant, publish=publish, clock=clock, rows=rows)


def test_empty_and_partly_published_sweeps_retry_before_pinning_root(lab_network):
    lab = lab_network
    # Include more than one top-level prefix so a gap on 'f' leaves a child
    # proposal published under a content key but cannot commit the allocation.
    worker, _ = lab.applicant()
    for _ in range(32):
        if lab.applicant()[0][7] != worker[7]:
            break
    else:
        pytest.fail("no second test prefix")
    allocation = lab.proposer
    channel, client = allocation.ch, allocation.ch.client
    root_key = channel.address(PLAN, lab.parent["model_id"], "")
    pin = channel.root / "proposals" / (lab.parent["model_id"][7:] + ".json")
    client.empty = {1, 3}  # First the count sweep, then the second sweep after a good count.
    client.partial = {5}
    for completed in (1, 3, 5):
        with pytest.raises(TimeoutError, match="eligible capacity"):
            allocation.propose(page_size=1)
        assert client.sweep == completed and not pin.exists() and not lab.rows[root_key]
        lab.clock.now += 3
    assert channel.writes > 0
    root = allocation.propose(page_size=1)
    assert client.sweep == 7 and root["assigned"] >= 2
    assert json.loads(pin.read_text()) == root and len(lab.rows[root_key]) == 1
    # Even a new local channel after restart must use the exact same pinned layout.
    lab.clock.now += 60
    restart = lab.actor(channel.agent)
    assert restart.propose(page_size=1) == root
    assert restart.ch.client.sweep == 0 and len(lab.rows[root_key]) == 1


def test_seventeen_workers_receive_only_their_certified_path_and_late_member_waits(lab_network):
    lab = lab_network
    admitted = dict(lab.applicant() for _ in range(17))
    omitted, late_proof = lab.applicant(available=False)
    root = lab.proposer.propose(minimum=17, page_size=1)
    assert root["assigned"] == 17 and len(root["children"]) <= 16
    assert lab.publish(omitted, late_proof)
    assert lab.proposer.propose(minimum=17, page_size=1) == root
    # More than sixteen identities force at least one nontrivial path.
    counts = Counter(agent[7] for agent in admitted)
    selected = next(agent for agent in admitted if counts[agent[7]] > 1)
    chosen = lab.actor(selected)
    with pytest.raises(TimeoutError):
        chosen.mine()  # A signed proposal alone has no assignment authority.

    for reviewer in lab.reviewers.values():
        reviewer.ch.timeout = 30
    with ThreadPoolExecutor(max_workers=4) as pool:
        certified = list(pool.map(lambda a: a.certify(), lab.reviewers.values()))
    assert certified == [root] * 4
    for reviewer in lab.reviewers.values():
        assert reviewer.ch.bindings.keys() <= lab.reviewers.keys()
        proposal, certificate, voters = reviewer.ch.certified(lab.parent, *plan_slot(""))
        assert proposal == root and len(voters) == len(certificate["signatures"]) == 2

    chosen.ch.client.votes_read.clear()
    book, proof = chosen.mine()
    prefix = book["spec"]["shard"]
    assert selected[7:].startswith(prefix) and len(prefix) >= 2
    assert set(book["assignments"]) == {selected} and proof == admitted[selected]
    assert scheduling.lesson(book, lab.parent, selected, lab.policy, proof)["windows"] == 4
    path = [chosen.ch.address(lab.parent["model_id"], *plan_slot(prefix[:i])) for i in range(len(prefix)+1)]
    leaf = chosen.tree.layout(book)
    assert chosen.ch.client.votes_read == path + [
        chosen.ch.address(PLAN, lab.parent["model_id"], enrollment.digest(leaf))]
    assert not chosen.ch.client.pages_read
    assert all(set(batch) <= lab.reviewers.keys() | {selected} for batch in chosen.ch.client.profile_batches)
    outsider = lab.actor(omitted)
    assert outsider.mine() is None
    assert not outsider.ch.client.pages_read
    assert all(set(batch) <= lab.reviewers.keys() | {omitted} for batch in outsider.ch.client.profile_batches)


def test_slow_publication_rebudgets_before_pinning_an_expired_root(lab_network, monkeypatch):
    lab = lab_network
    for _ in range(3):
        lab.applicant()
    proposer = lab.proposer
    original = proposer.ch.send
    def delay_once(value, *parts, **kwargs):
        original(value, *parts, **kwargs)
        if lab.clock.now == 0:
            lab.clock.now = 90
    monkeypatch.setattr(proposer.ch, "send", delay_once)
    with pytest.raises(TimeoutError, match="eligible capacity"):
        proposer.propose()
    assert not lab.rows[proposer.ch.address(PLAN, lab.parent["model_id"], "")]
    assert proposer._planning_seconds >= 270
    root = proposer.propose()
    assert root["assigned"] == 3
    key, expected = next(iter(root["children"].items()))
    page = proposer.proposal(key, expected)
    while "spec" not in page:
        key, expected = next(iter(page["layout"]["children"].items()))
        page = proposer.proposal(key, expected)
    assert page["spec"]["start"] >= lab.clock.now + 270
    lab.clock.now += 3
    assert proposer.propose() == root
