"""Simulated conductor views with genuine bindings, application, grant and capacity signatures."""
from copy import deepcopy
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from test_sharded_discovery import MemoryIndex
from velveteen import coordination as hc, discovery, education, enrollment as en, open_admission as oa, scheduling
from velveteen.identity import create_identity
from velveteen.synchronization import SyncPolicy


def setup_network(tmp_path, *, quota=256, issuers=4):
    path = Path(__file__).resolve().parents[1] / "evidence/continuous-education-v1/network.json"
    raw = json.loads(path.read_text())["policy"]
    index = MemoryIndex()
    keys, clients = {}, {}

    def member():
        key = tmp_path / f"key-{len(keys)}"
        agent = create_identity(key)["agent_id"]
        keys[agent] = key
        clients[agent] = index.as_agent(key.name)
        assert discovery.register(clients[agent], key) == agent
        return agent

    founders = sorted(member() for _ in range(2))
    ring = sorted(member() for _ in range(issuers))
    raw.update(members=founders, education_policy=education.policy_for(founders))
    old = SyncPolicy.parse(raw)
    proposal = en.proposal(old, old.seed, ring, quota=quota, rate_seconds=60, replicas=4)
    endorsements = [en.endorse(old, old.seed, proposal, keys[f]) for f in founders]
    policy = en.upgrade(old, proposal, endorsements).education
    parent = old.seed

    def registrar(who, **kwargs):
        return oa.Registrar(clients[who], policy, keys[who], **kwargs)

    def poll(who):
        return oa.request(clients[who], parent, policy, keys[who])

    return SimpleNamespace(index=index, parent=parent, policy=policy, keys=keys, clients=clients,
                           member=member, ring=ring, registrar=registrar, poll=poll)


def sweep(registrar, parent):
    return [registrar.step(parent) for _ in range(16 * 4)]


def test_default_inspection_test_only_vetting_issuer_failover_and_resume(tmp_path):
    net = setup_network(tmp_path, issuers=6)
    worker = net.member()
    primary, *live = en.registrars(net.policy, worker)
    assert net.poll(worker) is None and net.poll(worker) is None
    address = hc.application_index(net.policy, 0, primary)
    assert len(net.index.items[address, worker[7]]) == 1
    observer = net.registrar(live[0])
    rows = sweep(observer, net.parent)
    assert len({(r["primary"], r["prefix"]) for r in rows}) == 64
    assert [r["eligible"] for r in rows if r["eligible"]] == [(worker,)]
    assert not any(r["granted"] for r in rows)
    with pytest.raises(ValueError):
        net.registrar(live[0], test_only_auto_grant=1)
    denied = net.registrar(live[0], test_only_auto_grant=True, vet=lambda _: False)
    assert not any(r["granted"] for r in sweep(denied, net.parent))
    for registrar in live:
        assert net.poll(worker) is None
        calls = sweep(net.registrar(registrar, test_only_auto_grant=True, vet=lambda a: a == worker), net.parent)
        assert [r["granted"] for r in calls if r["granted"]] == [(worker,)]
    proof = net.poll(worker)
    en.verify(net.policy, worker, 31, proof)
    assert net.poll(worker) == proof
    resumed = net.registrar(live[-1], test_only_auto_grant=True)
    assert not any(r["granted"] for r in sweep(resumed, net.parent))
    with pytest.raises(ValueError):
        oa.request(net.clients[worker], {**net.parent, "model_id": en.digest("fork")}, net.policy, net.keys[worker])


def test_stalled_application_does_not_starve_same_primary_and_revocation_survives_epoch(tmp_path, monkeypatch):
    net = setup_network(tmp_path)
    worker = net.member()
    primary = en.issuer(net.policy, worker)
    for _ in range(160):
        other = net.member()
        if other[7] != worker[7] and en.issuer(net.policy, other) == primary:
            break
    else:
        pytest.fail("no second test identity on this primary")
    assert net.poll(worker) is None and net.poll(other) is None
    client, key = net.clients[primary], net.keys[primary]
    address = hc.application_index(net.policy, 0, primary)
    original = client.call

    def missing(operation, **kw):
        result = original(operation, **kw)
        if operation == "discovery-page-v1" and (kw["address"], kw["prefix"]) == (address, worker[7]):
            result.update(missing=1, links=result["links"] + 1)
        return result

    registrar = net.registrar(primary, test_only_auto_grant=True)
    with monkeypatch.context() as m:
        m.setattr(client, "call", missing)
        results = sweep(registrar, net.parent)
        stalled, = [r for r in results if r["pending"]]
        assert not stalled["eligible"] and stalled["next_prefix"] != stalled["prefix"]
        assert [r["granted"] for r in results if r["granted"]] == [(other,)]
    assert [r["granted"] for r in sweep(registrar, net.parent) if r["granted"]] == [(worker,)]
    assert hc.revoke(client, net.policy, key, 0, worker)
    later = dict(net.parent, generation=32, model_id=en.digest("simulated next epoch"))
    assert oa.request(net.clients[worker], later, net.policy, net.keys[worker]) is None
    restarted = net.registrar(primary, test_only_auto_grant=True)
    results = sweep(restarted, later)
    assert [r["revoked"] for r in results if r["revoked"]] == [(worker,)]
    assert not any(r["granted"] for r in results)
    with pytest.raises(ValueError, match="stale"):
        restarted.step(net.parent)


def test_signed_rate_survives_registrar_restart_and_ignores_duplicate_grants(tmp_path, monkeypatch):
    net = setup_network(tmp_path, quota=1)
    one, two = net.member(), net.member()
    assert net.poll(one) is None and net.poll(two) is None
    now = 100
    monkeypatch.setattr(en, "time", SimpleNamespace(time=lambda: now))
    officer = net.ring[0]

    def run():
        return sweep(net.registrar(officer, test_only_auto_grant=True), net.parent)

    first = run()
    included, = [a for r in first for a in r["granted"]]
    assert any(r["rate_limited"] for r in first)
    assert not any(r["granted"] for r in run())
    now += 61
    assert {a for r in run() for a in r["granted"]} == {one, two} - {included}
    for change in ({"grants_per_issuer": 100}, {"prefix_index_v1": 1}, {"endorsements": []}):
        with pytest.raises(ValueError):
            oa.Registrar(net.clients[officer], {**net.policy, **change}, net.keys[officer],
                         test_only_auto_grant=True)


def test_signed_ancestor_rows_duplicate_links_tag_overflow_and_pending_child(tmp_path, monkeypatch):
    net = setup_network(tmp_path)
    buckets = {}
    for _ in range(129):  # Pigeonhole guarantee of at least one nine-worker prefix.
        agent = net.member()
        members = buckets.setdefault(agent[7], [])
        members.append(agent)
        if len(members) == 9:
            break
    expected = {}
    for i, agent in enumerate(members, start=1):
        application = en.request(net.policy, net.keys[agent], 0)
        shares = [en.authorize(net.policy, net.keys[v], 0, application) for v in net.ring[:3]]
        proof = "".join(sorted(shares))
        assert scheduling.publish_offer(net.clients[agent], net.parent, net.policy, net.keys[agent], proof,
                                        i, control=Event())
        expected[agent] = {"steps": i, "lease": proof}

    prefix = agent[7]
    address = scheduling._offer_address(net.parent, net.policy)
    top = net.index.items[address, prefix]
    assert len(top) == 8 and len(net.index.items[address, agent[7:9]]) == 1
    reader = net.index.as_agent("observer")

    def read():
        return list(oa.offer_pages(reader, net.parent, net.policy))

    pages = read()
    assert [key for key, _ in pages] == sorted({worker[7:9] for worker in members})
    assert {a: item for _, rows in pages for a, item in rows.items()} == expected
    assert sum(len(rows) for _, rows in pages) == 9
    # The same immutable offer can appear at two depths after a racing split.
    child = top[0]["key"][7:9]
    mirror = deepcopy(top[0])
    net.index.items.setdefault((address, child), []).append(mirror)
    assert read() == pages
    original = reader.call
    queries = []

    def overloaded(operation, **kw):
        if operation != "discovery-page-v1":
            return original(operation, **kw)
        cursor = kw["prefix"]
        queries.append(cursor)
        assert kw["address"] == address
        if cursor == prefix or cursor.startswith(prefix + ":"):
            tag = cursor.split(":")[-1]
            rows = [r for r in top if r["key"][7:].startswith(tag)] * 3
            overflow = len(rows) > discovery.PAGE_SIZE
            return dict(**kw, rows=[] if overflow else rows, links=len(rows), overflow=overflow,
                        split=len(rows) >= 8, missing=0)
        return original(operation, **kw)

    with monkeypatch.context() as m:
        m.setattr(reader, "call", overloaded)
        assert read() == pages
        assert all(prefix + ":" + prefix + digit in queries for digit in discovery.HEX)

    def delayed(operation, **kw):
        result = original(operation, **kw)
        if operation == "discovery-page-v1" and kw["prefix"] == child:
            result.update(missing=1, links=result["links"] + 1)
        return result

    with monkeypatch.context() as m:
        m.setattr(reader, "call", delayed)
        with pytest.raises(oa.Pending):
            read()
    assert read() == pages
    mirror["author"] = "different binding"
    with pytest.raises(ValueError, match="conflicting"):
        read()


def test_large_verified_offer_iterator_is_lazy_disjoint_and_splits_ancestor_spill(tmp_path, monkeypatch):
    # Synthetic routing only. The previous test exercises real authentication.
    net = setup_network(tmp_path)
    calls = 0

    def verified(client, parent, policy, prefix):
        nonlocal calls
        calls += 1
        assert 1 <= len(prefix) <= 3
        split = len(prefix) < 3
        offers = {}
        for i in range(8 if split else 7):
            identity = (prefix.ljust(3, "0") + str(len(prefix)) + str(i)).ljust(64, "0")
            offers["sha256:" + identity] = {"steps": 1, "lease": "synthetic"}
        rows = [{"key": a, "author": "scripted", "body": o} for a, o in offers.items()]
        return discovery.Page(rows, "unused", False, split, False), offers

    monkeypatch.setattr(scheduling, "read_offers", verified)
    stream = oa.offer_pages(object(), net.parent, net.policy)
    assert calls == 0
    count, previous = 0, None
    for prefix, rows in stream:
        if previous is None:
            assert calls == 3
        else:
            assert previous < prefix and not prefix.startswith(previous)
        assert 1 <= len(rows) <= discovery.PAGE_SIZE
        assert all(a[7:].startswith(prefix) for a in rows)
        previous = prefix
        count += len(rows)
    assert calls == 16 + 256 + 4096
    assert count == 16*8 + 256*8 + 4096*7


def test_keyed_offer_revalidation_requires_exact_parent_identity_and_live_binding(tmp_path, monkeypatch):
    net = setup_network(tmp_path)
    worker = net.member()
    assert net.poll(worker) is None
    for registrar in net.ring[:3]:
        sweep(net.registrar(registrar, test_only_auto_grant=True), net.parent)
    proof = net.poll(worker)
    reader = net.index.as_agent("reviewer")
    expected = {"steps": 1, "lease": proof}

    def verify(value=expected):
        return oa.verify_offer(reader, net.parent, net.policy, worker, value)

    with pytest.raises(oa.Pending):
        verify()
    assert scheduling.publish_offer(net.clients[worker], net.parent, net.policy, net.keys[worker], proof,
                                    1, control=Event())
    assert verify() is True
    for invalid in (dict(expected, steps=2), dict(expected, steps=True), dict(expected, lease=proof[:192]*3),
                    dict(expected, extra="ignored"), {"steps": 1}):
        with pytest.raises(ValueError):
            verify(invalid)
    original = reader.call

    def missing(operation, **kw):
        if operation == "profiles-by-id":
            return []
        return original(operation, **kw)

    with monkeypatch.context() as m:
        m.setattr(reader, "call", missing)
        with pytest.raises(oa.Pending):
            verify()

    def gap(operation, **kw):
        result = original(operation, **kw)
        if operation == "discovery-page-v1":
            result.update(missing=1, links=result["links"] + 1)
        return result

    with monkeypatch.context() as m:
        m.setattr(reader, "call", gap)
        with pytest.raises(oa.Pending):
            verify()
    address = scheduling._offer_address(net.parent, net.policy)
    rows = net.index.items[address, worker[7]]
    unaltered = deepcopy(rows[0])
    rows[0]["author"] = "foreign-author"
    with pytest.raises(ValueError, match="binding"):
        verify()
    rows[0] = deepcopy(unaltered)
    rows[0]["body"]["proof"] = proof[:192]
    with pytest.raises(ValueError):
        verify()
    rows[0] = deepcopy(unaltered)
    rows[0]["key"] = "sha256:" + ("f" if worker[7] == "0" else "0") * 64
    with pytest.raises(ValueError, match="route"):
        verify()
    rows[0] = unaltered
    assert verify() is True


def test_late_fourth_signature_does_not_change_an_already_signed_offer(tmp_path):
    from velveteen.identity import load_identity, public_key_bytes

    net = setup_network(tmp_path)
    worker = net.member()
    assert net.poll(worker) is None
    # Shares sort by their signing key. Withhold the first until a quorum has been used.
    last, *live = sorted(net.ring, key=lambda a: public_key_bytes(load_identity(net.keys[a])))
    for voter in live:
        sweep(net.registrar(voter, test_only_auto_grant=True), net.parent)
    initial = net.poll(worker)
    client, key = net.clients[worker], net.keys[worker]
    assert scheduling.publish_offer(client, net.parent, net.policy, key, initial, 2, control=Event())
    sweep(net.registrar(last, test_only_auto_grant=True), net.parent)
    alternate = en.fetch(client, net.policy, worker, 0)
    en.verify(net.policy, worker, 0, alternate)
    assert alternate != initial
    assert net.poll(worker) == initial
    assert not scheduling.publish_offer(client, net.parent, net.policy, key, net.poll(worker), 2, control=Event())
    with pytest.raises(ValueError):
        oa.verify_offer(client, net.parent, net.policy, worker, {"steps": 2, "lease": alternate})


def test_persistent_profile_reads_are_opt_in_and_use_a_separate_read_only_signer(tmp_path, monkeypatch):
    from velveteen import holochain_bridge as bridge

    class Session:
        def __init__(self):
            self.calls, self.closed = [], False

        def request(self, config, payload):
            self.calls.append((config, payload))
            return []

        def close(self):
            self.closed = True

    detached = []
    monkeypatch.setattr(bridge, "_PeerSession", Session)
    monkeypatch.setattr(bridge, "call_holochain", lambda req: detached.append(req))
    token = tmp_path / "disposable.token"
    bridge.write_secret_file(token, "dGVzdA==")
    options = dict(admin_url="ws://127.0.0.1:1", app_url="ws://127.0.0.1:2", token_file=token, checkpoint_sync=True)
    old = bridge.HolochainClient(**options)
    old.call("profiles-by-id", agent_ids=[en.digest("sample")])
    assert old.profile_session is None and old.discovery_session is None
    assert len(detached) == 1 and detached[0]["signing_credentials_file"].endswith(".profiles-v1.token")
    old.close()
    client = bridge.HolochainClient(**options, discovery_session=True)
    with_client = (client.profile_session, client.discovery_session, client.session)
    for _ in range(2):
        client.call("profiles-by-id", agent_ids=[en.digest("sample")])
    client.call("discovery-page-v1", address=en.digest("address"), prefix="0")
    client.call("keyed-profile-v1", profile={})
    client.call("publish-generation-vote", vote={})
    assert len(detached) == 1
    assert [[r["operation"] for _, r in s.calls] for s in with_client] == [
        ["profiles-by-id", "profiles-by-id"], ["discovery-page-v1", "keyed-profile-v1"], ["publish-generation-vote"]]
    paths = [s.calls[0][0]["signing_credentials_file"] for s in with_client]
    assert len(set(paths)) == 3 and paths[0] == detached[0]["signing_credentials_file"]
    assert all(c["operation"] == "profiles-by-id" for c, _ in client.profile_session.calls)
    assert all(c["operation"] == "discovery-page-v1" for c, _ in client.discovery_session.calls)
    client.close()
    assert all(s.closed for s in with_client)
