"""Real control signatures and keyed profiles, with a local clock and simulated zome delivery."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
import sqlite3
from threading import Event
from types import SimpleNamespace

import pytest

from test_open_allocation import Conductor
from test_open_registry import lab, trial
from test_parallel_handover import Clock
from test_sharded_discovery import MemoryIndex
from velveteen import discovery, education, enrollment as en, open_observations, scheduling
from velveteen.dataset import canonical_json, sha256_bytes
from velveteen.federation import CONTRIBUTION_SCHEMA
from velveteen.identity import create_identity, load_identity, public_key_bytes
from velveteen.open_observations import Observations
from velveteen.open_training import OpenChannel
from velveteen.parallel_network import DOMAIN
from velveteen.parallel_reduction import slot


@pytest.fixture
def review(trial, monkeypatch):
    t = trial
    clock = Clock()
    clock.now = 10
    monkeypatch.setattr(open_observations, "time", clock)
    parent, auth = t.registry.checked_training_state()["active"], t.registry.authority()
    policy = auth.network.education
    assigned = {p: auth.panel(parent, *slot(0, 0, p)) for p in t.multi}
    # Three two-member panels on four keys guarantee at least one overlap.
    reviewer = Counter(a for panel in assigned.values() for a in panel).most_common(1)[0][0]
    key = t.reviewers[reviewer]
    index, rows = MemoryIndex(), defaultdict(list)
    actor = index.as_agent(key.name)
    assert discovery.register(actor, key) == reviewer
    client = Conductor(actor, rows, clock, scheduling._offer_address(parent, policy))
    ch = OpenChannel(client, key, t.registry, timeout=0)
    client.profile_batches.clear()
    pulls = []
    artifact = t.tmp_path / "synthetic-payload"
    artifact.write_bytes(b"x")

    def fetch(conductor, author, ref):
        assert conductor is client and ch.completed is not None
        pulls.append((author, ref))
        return artifact

    monkeypatch.setattr(ch.transfer, "fetch", fetch)

    def page(prefix, owner, identity):
        assert discovery.register(index.as_agent(identity.name), identity) == owner
        request = en.request(policy, identity, parent["generation"])
        lease = "".join(sorted(en.authorize(policy, k, parent["generation"], request)
                               for k in list(t.reviewers.values())[:3]))
        book = scheduling.schedule(parent["model_id"], parent["generation"], {owner: 2},
                                   start=10, lease_seconds=4, group_size=3, batch=2, shard=prefix)
        plan = scheduling.lesson(book, parent, owner, policy, lease)
        source = education.provenance(plan)
        key = load_identity(identity)
        manifest = dict(public_key=public_key_bytes(key).hex(), agent_id=owner, kind="velveteen-model-delta",
                        schema_version=CONTRIBUTION_SCHEMA, parent_checkpoint_id=parent["model_id"],
                        tokenizer_id=parent["tokenizer_id"], local_steps=2, delta_bytes=1,
                        delta_sha256=sha256_bytes(b"x"), dataset_id=source["dataset_id"],
                        dataset_source=source["source"], dataset_license=source["license"],
                        dataset_manifest_hash=en.digest(source)[7:],
                        training_tokens=plan["windows"] * parent["architecture"]["context_length"],
                        training_config=dict(steps=2, batch_size=2, learning_rate=5e-5,
                                             grad_clip=.5, gradient_accumulation=1))
        signature = key.sign(canonical_json(manifest)).hex()
        signed = dict(manifest, signature=signature,
                      contribution_id=en.digest(dict(manifest=manifest, signature=signature)))
        offer = dict(manifest=signed, reference=dict(id=en.digest("artifact"), bytes=1,
                                                      sha256=manifest["delta_sha256"]))
        address = ch.address("submission", parent["model_id"], owner)

        def publish(value=offer, *, author=identity.name, at=address, signer=key):
            body = dict(at=at, value=value)
            data = dict(body=body, signature=en.sign(signer, DOMAIN, body))
            rows[address] = [dict(parent_model_id=address, author=author, envelope_json=json.dumps(data))]

        return SimpleNamespace(args=(book, {owner: lease}), owner=owner, address=address,
                               identity=identity, offer=offer, publish=publish)

    pages = [page(prefix, *next(iter(keys.items()))) for prefix, keys in sorted(t.multi.items())
             if reviewer in assigned[prefix]]
    first, second = pages[:2]
    try:
        yield SimpleNamespace(**locals())
    finally:
        ch.transfer.close()


def test_missing_first_page_and_delayed_second_are_observed_independently(review, monkeypatch):
    r = review
    r.clock.now = 9
    r.first.publish()
    r.second.publish()
    r.client.visible_at.update({r.first.address: 14, r.second.address: 12})
    checked = []
    read = r.ch.messages

    def messages(*parts, **kwargs):
        checked.append((parts[-1], r.clock.now))
        return read(*parts, **kwargs)

    monkeypatch.setattr(r.ch, "messages", messages)
    with Observations(r.ch, r.parent) as seen:
        seen.collect(page.args for page in [r.first, r.second])
        assert r.clock.now == 14 and not r.pulls
        assert all(10 <= stamp < 14 for _, stamp in checked)
        assert (r.second.owner, 12) in checked
        assert seen.receive(*r.first.args) == {}
        folder = seen.receive(*r.second.args)[r.second.owner]
        assert (folder / "update.safetensors").samefile(r.artifact)
        assert r.ch.completed is None and r.pulls == [(r.second.identity.name, r.second.offer["reference"])]
    with pytest.raises(sqlite3.ProgrammingError):
        seen.db.execute("SELECT 1")
    # A new reviewer run cannot borrow an old observation after expiry.
    with Observations(r.ch, r.parent) as restarted:
        restarted.collect([r.second.args])
        assert restarted.receive(*r.second.args) == {}


def test_wrong_profile_signer_or_address_never_admitted_and_early_reads_do_not_count(review, monkeypatch):
    r, p = review, review.first
    for bad in (dict(author="unbound"), dict(at=r.second.address),
                dict(signer=load_identity(r.second.identity))):
        p.publish(**bad)
        r.clock.now = 10
        with Observations(r.ch, r.parent) as seen:
            seen.collect([p.args])
            assert seen.receive(*p.args) == {}
    p.publish()
    read = r.ch.messages
    for boundary in (9, 14, 15):
        r.clock.now = 10

        def delayed(*args, **kwargs):
            value = read(*args, **kwargs)
            if value:
                r.clock.now = boundary
                r.rows[p.address].clear()
            return value

        p.publish()
        monkeypatch.setattr(r.ch, "messages", delayed)
        # A backwards jump cannot turn the result into an in-window read.
        with Observations(r.ch, r.parent) as seen:
            seen.collect([p.args])
            assert seen.receive(*p.args) == {}
    assert not r.pulls


def test_unobserved_owner_changed_window_or_offer_and_rebound_author_fail_closed(review):
    r, p = review, review.first
    p.publish()
    with Observations(r.ch, r.parent) as seen:
        with pytest.raises(ValueError, match="incomplete"):
            seen.receive(*p.args)
        seen.collect([p.args])
        r.clock.now = 25
        with pytest.raises(ValueError, match="missing or changed"):
            seen.receive(*r.second.args)
        book, grants = p.args
        changed = scheduling.restore(dict(book["spec"], start=11), [])
        with pytest.raises(ValueError, match="missing or changed"):
            seen.receive(changed, grants)
        altered = deepcopy(p.offer)
        altered["reference"]["id"] = en.digest("other artifact")
        p.publish(altered)
        with pytest.raises(ValueError, match="conflicting late submission"):
            seen.receive(*p.args)
        assert r.ch.completed is None and not r.pulls
        p.publish()
        r.ch.forget_page()
        r.index.profiles[:] = [row for row in r.index.profiles if row["profile"]["agent_id"] != p.owner]
        assert discovery.register(r.index.as_agent("new author"), p.identity) == p.owner
        with pytest.raises(ValueError, match="changed observation author"):
            seen.receive(*p.args)
    assert r.ch.completed is None and not r.pulls


def test_bad_inner_manifest_wrong_parent_or_reference_never_freeze_a_receipt(review):
    r, p = review, review.first
    for field, value in (("agent_id", r.second.owner), ("parent_checkpoint_id", en.digest("stale")),
                         ("dataset_id", en.digest("other lesson")), ("delta_bytes", True),
                         ("signature", "00" * 64), ("local_steps", 3)):
        altered = deepcopy(p.offer)
        m = altered["manifest"]
        m[field] = value
        if field == "local_steps":
            # Recompute the public ID so the invalid inner signature is tested on its own.
            unsigned = {k: v for k, v in m.items() if k not in ("signature", "contribution_id")}
            m["contribution_id"] = en.digest(dict(manifest=unsigned, signature=m["signature"]))
        p.publish(altered)
        with Observations(r.ch, r.parent) as seen:
            with pytest.raises(ValueError, match="invalid signed work"):
                seen.collect([p.args])
            with pytest.raises(ValueError, match="incomplete"):
                seen.receive(*p.args)
    assert not r.pulls


def test_keyed_batches_beyond_one_page_no_profile_wait_or_population_binding_cache(review, monkeypatch):
    r = review
    pages = []
    i = 0
    while len(pages) < 33:
        key = r.t.tmp_path / f"additional-{i}"
        i += 1
        owner = create_identity(key)["agent_id"]
        prefix = owner[7:]
        if r.reviewer in r.auth.panel(r.parent, *slot(0, 0, prefix)):
            p = r.page(prefix, owner, key)
            p.publish()
            pages.append(p)
    r.index.profiles[:] = [row for row in r.index.profiles if row["profile"]["agent_id"] != pages[0].owner]
    r.rows[pages[1].address].clear()
    r.rows[pages[2].address].clear()
    r.client.visible_at[pages[3].address] = 12
    read = r.ch.messages

    def slow_hints(*parts, **kwargs):
        if kwargs["sources"] and parts[-1] in (pages[1].owner, pages[2].owner):
            r.clock.now += 2  # Two serial hint timeouts would lose the fourth owner.
        return read(*parts, **kwargs)

    monkeypatch.setattr(r.ch, "messages", slow_hints)
    with Observations(r.ch, r.parent) as seen:
        seen.collect(p.args for p in pages)
        assert not r.pulls and r.ch.bindings.keys() == {r.reviewer}
        assert [len(batch) for batch in r.client.profile_batches[:3]] == [16, 16, 1]
        for p in pages[:3]:
            assert seen.receive(*p.args) == {}
        for p in pages[3:]:
            assert seen.receive(*p.args).keys() == {p.owner}
            assert r.ch.bindings.keys() == {r.reviewer}
        assert len(r.pulls) == 30


def test_no_unassigned_or_partial_collection_after_stop_or_storage_error(review):
    r, p = review, review.first
    r.ch.agent = next(a for a in r.t.reviewers if a not in r.assigned[p.args[0]["spec"]["shard"]])
    with Observations(r.ch, r.parent) as seen, pytest.raises(ValueError, match="unassigned"):
        seen.collect([p.args])
    r.ch.agent = r.reviewer
    p.publish()
    with Observations(r.ch, r.parent) as seen:
        seen.db.execute("PRAGMA query_only=ON")
        with pytest.raises(sqlite3.OperationalError):
            seen.collect([p.args])
        with pytest.raises(ValueError, match="incomplete"):
            seen.receive(*p.args)
    r.ch.control = Event()
    r.ch.control.set()
    with Observations(r.ch, r.parent) as seen, pytest.raises(InterruptedError):
        seen.collect([p.args])
    assert not r.pulls
