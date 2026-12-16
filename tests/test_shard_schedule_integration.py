"""Offline admission → signed capacity → work pages. Only the Holochain views are scripted."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Event

import pytest

from test_sharded_discovery import MemoryIndex
from velveteen import coordination as hc, discovery, education, enrollment as en, scheduling
from velveteen.identity import create_identity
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
    policy = en.upgrade(old, change, signatures).education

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

    return old.seed, policy, first, late, live, index.as_agent("observer"), grant, offer


def test_replicated_grants_survive_lost_primary_delayed_pages_and_late_admission(network):
    parent, policy, first, late, live, reader, grant, offer = network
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

    def allocate(prefix, offers, prior=None):
        capacities = {agent: row["steps"] for agent, row in offers.items()}
        book = scheduling.schedule(parent["model_id"], 0, capacities, start=10, shard=prefix,
                                   prior=prior, batch=2)
        accepted = {agent: row["lease"] for agent, row in offers.items()}
        return book, scheduling.summarize(book, parent, policy, accepted)

    early_book, early_summary = allocate(first[7], ready)
    late_proof = grant(late, live[2:])
    assert en.fetch(duplicate, policy, late, 0) == late_proof
    assert offer(late, late_proof, 4)
    with pytest.raises(ValueError, match="no current assignment"):
        scheduling.lesson(early_book, parent, late, policy, late_proof)
    # Retrieving the old page after another grant cannot silently expand its original window.
    replay = scheduling.read_offers(reader, parent, policy, first[7])[1]
    assert allocate(first[7], replay) == (early_book, early_summary)
    with pytest.raises(ValueError, match="noncontiguous"):
        scheduling.merge_summaries([early_summary, early_summary])
    late_offers = scheduling.read_offers(duplicate, parent, policy, late[7])[1]
    prior = {lane: span[1] for lane, span in early_summary["lanes"].items()}
    late_book, late_summary = allocate(late[7], late_offers, prior)
    plan = scheduling.lesson(late_book, parent, late, policy, late_proof)
    assert education.proof_from({"dataset_source": education.provenance(plan)["source"]}) == late_proof
    root = scheduling.merge_summaries([early_summary, late_summary])
    assert (root["count"], root["windows"]) == (2, 14)
    assert sum(scheduling.advance_summary(parent, policy, root, [0, 0], [0, 0])["cursors"].values()) == 14


def test_reject_cross_prefix_offer_relabeling_and_reuse_in_nested_pages(network):
    parent, policy, first, other, live, reader, grant, offer = network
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
