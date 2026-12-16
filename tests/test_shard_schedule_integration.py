"""Offline admission, scheduling and prefix verification with scripted links and synthetic sums."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from test_sharded_discovery import MemoryIndex
from velveteen import authority, coordination as hc, discovery, education, enrollment as en, scheduling
from velveteen.identity import create_identity
from velveteen.parallel_reduction import RULES, Reduction, slot
from velveteen.prefix_reduction import PrefixReduction, plan_slot, result_slot
from velveteen.synchronization import SyncPolicy


class ScriptedReader:
    """Vary one observer's linked records without changing the publisher's view."""
    def __init__(self, client, *, missing=0, substitute=None):
        self.client, self.missing, self.substitute = client, missing, substitute

    def call(self, operation, **kwargs):
        response = self.client.call(operation, **kwargs)
        if operation != "discovery-page-v1":
            return response
        rows = response["rows"] if self.substitute is None else [self.substitute]
        # An identical link can arrive twice. A missing target must still stall the page.
        rows = rows + deepcopy(rows)
        return dict(response, rows=rows, missing=self.missing, links=len(rows) + self.missing)


@pytest.fixture
def network(tmp_path):
    seed_policy = Path(__file__).resolve().parents[1] / "evidence/continuous-education-v1/network.json"
    raw = json.loads(seed_policy.read_text())["policy"]
    keys = {}

    def new_key(name):
        key = tmp_path / name
        agent = create_identity(key)["agent_id"]
        keys[agent] = key
        return agent

    founders = sorted(new_key(f"founder-{i}") for i in range(2))
    issuers = [new_key(f"registrar-{i}") for i in range(4)]
    raw.update(members=founders, education_policy=education.policy_for(founders))
    old = SyncPolicy.parse(raw)
    change = en.proposal(old, old.seed, issuers, rate_seconds=60, replicas=4)
    signatures = [en.endorse(old, old.seed, change, keys[f]) for f in founders]
    enrolled = en.upgrade(old, change, signatures)
    policy = enrolled.education

    # Exercise distinct top-level pages without assuming any particular random key hash.
    workers = {}
    for i in range(32):
        agent = new_key(f"worker-{i}")
        workers.setdefault(agent[7], agent)
        if len(workers) == 2:
            break
    first, late = sorted(workers.values())
    offline = en.issuer(policy, first)
    live = sorted(set(issuers) - {offline})
    index = MemoryIndex()
    clients = {}
    for agent in [*live, first, late]:
        client = clients[agent] = index.as_agent(keys[agent].name)
        assert discovery.register(client, keys[agent]) == agent
    for agent in (first, late):
        body = hc.apply(clients[agent], policy, keys[agent], 0)
        for voter in live:
            view, seen = hc.pending_page(clients[voter], policy, keys[voter], 0, body["issuer"], agent[7])
            assert not view.pending and seen[agent]["body"] == body

    def grant(agent, voters):
        for voter in voters:
            assert hc.grant(clients[voter], policy, keys[voter], 0, agent)
            assert not hc.grant(clients[voter], policy, keys[voter], 0, agent)
        return en.fetch(clients[agent], policy, agent, 0)

    def offer(agent, proof, steps):
        return scheduling.publish_offer(clients[agent], old.seed, policy, keys[agent], proof,
                                        steps, control=Event())

    def allocate(prefix, offers, prior=None):
        capacities = {agent: row["steps"] for agent, row in offers.items()}
        book = scheduling.schedule(old.seed["model_id"], 0, capacities, start=10, shard=prefix,
                                   prior=prior, batch=2)
        accepted = {agent: row["lease"] for agent, row in offers.items()}
        return book, scheduling.summarize(book, old.seed, policy, accepted)

    return SimpleNamespace(enrolled=enrolled, founders=[keys[f] for f in founders], workers=(first, late),
                           live=live, reader=index.as_agent("observer"), grant=grant, offer=offer, allocate=allocate)


def test_replicated_grants_survive_lost_primary_delayed_pages_and_late_admission(network):
    parent, policy = network.enrolled.seed, network.enrolled.education
    first, late = network.workers
    reader, live, grant, offer = network.reader, network.live, network.grant, network.offer
    assert en.issuer(policy, first) not in live
    proof = grant(first, live)
    body = en.statement(policy, first, 0)
    assert {en.signer(proof[i:i+192], "velveteen-lease-v1", body) for i in range(0, len(proof), 192)} == set(live)
    assert grant(late, live[:2]) is None
    duplicate = ScriptedReader(reader)
    assert en.fetch(duplicate, policy, late, 0) is None
    assert offer(first, proof, 3)
    assert not offer(first, proof, 3)
    assert not scheduling.read_offers(reader, parent, policy, late[7])[1]

    delayed, blocked = scheduling.read_offers(ScriptedReader(reader, missing=1), parent, policy, first[7])
    assert delayed.pending and delayed.next_prefix == first[7] and not blocked
    page, ready = scheduling.read_offers(duplicate, parent, policy, delayed.next_prefix)
    assert not page.pending and len(page.rows) == 1 and ready == {first: {"steps": 3, "lease": proof}}

    early_book, early_summary = network.allocate(first[7], ready)
    late_proof = grant(late, live[2:])
    assert en.fetch(duplicate, policy, late, 0) == late_proof
    assert offer(late, late_proof, 4)
    with pytest.raises(ValueError, match="no current assignment"):
        scheduling.lesson(early_book, parent, late, policy, late_proof)
    # Retrieving the old page after another grant cannot silently expand its original window.
    replay = scheduling.read_offers(reader, parent, policy, first[7])[1]
    assert network.allocate(first[7], replay) == (early_book, early_summary)
    with pytest.raises(ValueError, match="noncontiguous"):
        scheduling.merge_summaries([early_summary, early_summary])
    late_offers = scheduling.read_offers(duplicate, parent, policy, late[7])[1]
    prior = {lane: span[1] for lane, span in early_summary["lanes"].items()}
    late_book, late_summary = network.allocate(late[7], late_offers, prior)
    plan = scheduling.lesson(late_book, parent, late, policy, late_proof)
    assert education.proof_from({"dataset_source": education.provenance(plan)["source"]}) == late_proof
    root = scheduling.merge_summaries([early_summary, late_summary])
    assert (root["count"], root["windows"]) == (2, 14)
    assert sum(scheduling.advance_summary(parent, policy, root, [0, 0], [0, 0])["cursors"].values()) == 14


def test_reject_cross_prefix_offer_relabeling_and_reuse_in_nested_pages(network):
    parent, policy = network.enrolled.seed, network.enrolled.education
    first, other = network.workers
    reader, live, grant, offer = network.reader, network.live, network.grant, network.offer
    proof = grant(first, live)
    assert offer(first, proof, 3)
    with pytest.raises(ValueError):
        offer(other, proof, 3)
    page, offers = scheduling.read_offers(reader, parent, policy, first[7])
    row, = page.rows
    with pytest.raises(ValueError, match="route"):
        scheduling.read_offers(ScriptedReader(reader, substitute=row), parent, policy, other[7])
    # Relabeling the target and copying the other worker's real Holochain binding
    # still cannot authenticate the original worker's offer under the other key.
    binding = hc.profiles_by_id(reader, [other])[other]["holochain_agent_pubkey"]
    forged = dict(row, key=other, author=binding)
    assert scheduling.read_offers(ScriptedReader(reader, substitute=forged), parent, policy, other[7])[1] == {}

    def summarize(prefix):
        book = scheduling.schedule(parent["model_id"], 0, {first: offers[first]["steps"]},
                                   start=10, shard=prefix)
        return scheduling.summarize(book, parent, policy, {first: offers[first]["lease"]})

    with pytest.raises(ValueError, match="scheduling page"):
        summarize(other[7])
    with pytest.raises(ValueError, match="overlapping"):
        scheduling.merge_summaries([summarize(first[7]), summarize(first[7:9])])


def test_signed_prefix_layout_waits_for_both_replicated_grant_pages(network, tmp_path):
    enrolled = network.enrolled
    parent, policy = enrolled.seed, enrolled.education
    reviewers = {}
    for i in range(4):
        key = tmp_path / f"reviewer-{i}"
        reviewers[create_identity(key)["agent_id"]] = key
    charter = authority.proposal(enrolled, parent, reviewers, rules=RULES)
    approvals = [authority.endorse(enrolled, parent, charter, key) for key in network.founders]
    auth = authority.Authority(enrolled, charter, approvals, rules=RULES)

    def certify(purpose, data):
        result = en.digest(data)
        ballots = [auth.vote(parent, *purpose, result, reviewers[v]) for v in auth.panel(parent, *purpose)]
        return auth.certify(parent, *purpose, result, ballots)

    class ArithmeticFixture(Reduction):
        """No model, training or loss evaluation. Only the two input vectors are synthetic."""

        def __init__(self):
            self.auth, self.network, self.parent = auth, enrolled, parent
            self.state = {"x": torch.zeros(2)}

        def leaf(self, vector, agent, book, lease):
            plan = scheduling.lesson(book, parent, agent, policy, lease)
            return {"x": vector}, {"agent": agent, "assignment": plan["assignment_id"]}

    reduction = ArithmeticFixture()
    forest = PrefixReduction(reduction)
    first, late = network.workers
    vectors = {first: torch.tensor([1., 2.]), late: torch.tensor([-.75, 4.])}
    pages, prior, summaries = {}, {}, []
    for agent, steps in ((first, 3), (late, 4)):
        prefix = agent[7]
        proof = network.grant(agent, network.live)
        assert network.offer(agent, proof, steps)
        view, ready = scheduling.read_offers(ScriptedReader(network.reader), parent, policy, prefix)
        assert not view.pending and ready == {agent: {"steps": steps, "lease": proof}}
        book, summary = network.allocate(prefix, ready, prior)
        summaries.append(summary)
        layout = forest.layout(book)
        prior.update({lane: span[1] for lane, span in layout["reserved"]["lanes"].items()})
        grants = {agent: ready[agent]["lease"]}
        subtotal, group, _ = reduction.work(book, 0, grants, vectors.__getitem__)
        group_certificate = certify(slot(0, 0, prefix), group)
        total, result = forest.page(book, grants, group, group_certificate, subtotal)
        pages[prefix] = layout, result, certify(result_slot(layout), result), total

    left, right = first[7], late[7]
    root = forest.branch("", [pages[right][0], pages[left][0]])
    assert root["assigned"] == 2 and root["children"] == {p: en.digest(v[0]) for p, v in pages.items()}
    plan_certificate = certify(plan_slot(""), root)
    incomplete = deepcopy(plan_certificate)
    incomplete["signatures"].pop()
    with pytest.raises(ValueError, match="quorum"):
        forest.combine(root, incomplete, lambda _: pytest.fail("fetched before verifying layout quorum"))

    # A missing child stalls the signed plan. Replaying a sibling cannot fill the gap.
    delivered = {left: pages[left]}
    with pytest.raises(ValueError, match="missing certified prefix child"):
        forest.combine(root, plan_certificate, delivered.get)
    delivered[right] = pages[left]
    with pytest.raises(ValueError, match="unexpected prefix child"):
        forest.combine(root, plan_certificate, delivered.get)
    delivered[right] = pages[right]
    total, row = forest.combine(root, plan_certificate, delivered.get)
    forest.verify(root, row, certify(result_slot(root), row), total)
    assert total["x"].dtype == torch.float64 and torch.equal(total["x"], torch.tensor([.25, 6.]))
    assert row["inputs"] == en.digest([en.digest(pages[p][1]) for p in (left, right)])
    assert row["summary"] == scheduling.merge_summaries(summaries)
    assert (row["summary"]["count"], row["summary"]["windows"]) == (2, 14)
