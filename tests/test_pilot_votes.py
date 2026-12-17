"""Original hApp wire shape with synthetic delivery, real profiles, votes and replay."""
from base64 import b64encode
from copy import deepcopy
from contextlib import ExitStack
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest

from velveteen import rounds
from velveteen.dataset import canonical_json
from velveteen.enrollment import digest
from velveteen.generations import sign_approval
from velveteen.identity import create_identity, load_identity, public_key_bytes
from velveteen.peer_transport import _peer_profile, _profile_map
from velveteen.pilot_votes import DOMAIN, MAX_FRAME, PHASES, TARGET, PilotVotes
from velveteen.synchronization import DYNAMIC_POLICY, RoundPolicy, SyncPolicy, _model_id


class Client:
    def __init__(self, author, recipient):
        self.author, self.recipient = author, recipient
        self.sent = []

    def local_agent_pubkey(self):
        return self.author

    def call(self, operation, *, remote_agent_pubkey, contribution_id, frame_json):
        assert operation == "pilot-vote-v1" and contribution_id == TARGET
        assert self.recipient == remote_agent_pubkey and len(frame_json.encode()) <= MAX_FRAME
        assert json.loads(frame_json)["domain"] == DOMAIN
        self.sent.append(json.loads(frame_json))


def event(author, frame):
    return dict(event="transfer", from_agent=author, signal=dict(type="chunk", contribution_id=TARGET,
                chunk_index=0, total_chunks=1, bytes=b64encode(canonical_json(frame)).decode()))


def deliver(receiver, author, frame):
    assert receiver.handle(event(author, frame))
    receiver._queue.join()


def request(sender, client):
    sender.poll(client)
    sender._queue.join()
    return client.sent.pop()


@pytest.fixture
def pair(tmp_path):
    keys = [tmp_path / name for name in ("left", "right")]
    ids = [create_identity(k)["agent_id"] for k in keys]
    authors = ["holochain-A", "holochain-B"]
    profiles = _profile_map([dict(holochain_agent_pubkey=a,
                                  profile=_peer_profile(identity_path=k, holochain_agent_pubkey=a))
                             for k, a in zip(keys, authors)])
    seed = dict(version=1, architecture={"test": True}, parent_model_id=None, tokenizer_id=digest("tokens"),
                weight_hash=digest("seed"), generation=0)
    seed["model_id"] = _model_id(seed)
    datasets = [digest("primary"), digest("retention")]
    policy = SyncPolicy.parse(dict(schema=2, seed=seed, members=sorted(ids), evaluation_dataset_ids=datasets,
                                   round_policy=RoundPolicy(max_contributors=2).export()))
    contributors = {a: digest(["delta", a]) for a in sorted(ids)}
    manifest = dict(seed, generation=1, parent_model_id=seed["model_id"], weight_hash=digest("child"),
                    policy=DYNAMIC_POLICY, evaluation_dataset_ids=datasets, round_policy=policy.rounds.export(),
                    aggregation="uniform-mean-model-delta-v1",
                    contributors=[dict(agent_id=a, contribution_id=c) for a, c in contributors.items()])
    manifest["model_id"] = _model_id(manifest)
    losses = [dict(dataset_id=d, parent_loss=3., candidate_loss=2.9) for d in datasets]

    def inventory(i, phase, accepted=contributors):
        key = load_identity(keys[i])
        body = dict(parent=seed["model_id"], policy=policy.rounds.export(), accepted=accepted)
        domain = rounds.DOMAIN if phase == "inventory" else rounds.RECONCILE_DOMAIN
        return {phase: body, "public_key": public_key_bytes(key).hex(),
                "signature": key.sign(domain + canonical_json(body)).hex()}

    def approval(i, child=manifest, *, score=losses, individual=None):
        if individual is None:
            individual = {cid: losses for cid in contributors.values()}
        return dict(manifest=child, approval=sign_approval(child, keys[i], score, individual))

    def messages(i):
        return [inventory(i, p) for p in PHASES[:2]] + [approval(i)]

    clients = [Client(*authors), Client(*reversed(authors))]
    with ExitStack() as cleanup:
        def start(i, parent=seed):
            votes = PilotVotes(tmp_path / f"private-{i}", policy, ids[i])
            votes.start(clients[i])
            cleanup.callback(votes.close)
            votes.update(profiles, parent)
            return votes

        a, b = start(0), start(1)
        ca, cb = clients
        yield SimpleNamespace(**locals())


def test_all_phases_exchange_only_on_request_and_a_restarted_newer_peer_can_help(pair):
    r = pair
    for i, peer in enumerate((r.a, r.b)):
        for vote in r.messages(i):
            assert peer.exchange(r.clients[i], vote) == []
            assert peer.exchange(r.clients[i], vote) == []
    assert not r.ca.sent and not r.cb.sent
    # B gets A's votes first, verifies the chain, advances, then restarts.
    initial = request(r.b, r.cb)
    deliver(r.a, r.cb.author, initial)
    deliver(r.a, r.cb.author, initial)
    assert len(r.ca.sent) == 1
    deliver(r.b, r.ca.author, r.ca.sent.pop())
    received = [json.loads(row["envelope_json"]) for row in r.b.rows()]
    assert received == r.messages(0)
    approvals = [received[-1]["approval"], r.approval(1)["approval"]]
    head = r.policy.verify_chain([dict(manifest=r.manifest, approvals=approvals)])
    r.b.close()
    advanced = r.start(1, head)
    assert advanced.rows() == []
    deliver(advanced, r.ca.author, request(r.a, r.ca))
    reply = r.cb.sent.pop()
    deliver(r.a, r.cb.author, reply)
    rows = r.a.rows()
    assert [json.loads(row["envelope_json"]) for row in rows] == r.messages(1)
    for phase in PHASES[:2]:
        assert rounds.read_inventories(rows, r.seed["model_id"], r.profiles, r.policy.members,
                                      r.policy.rounds, phase=phase) == {r.ids[1]: r.contributors}
    r.a.update(r.profiles, head)
    deliver(r.a, r.cb.author, reply)
    assert r.a.rows() == []


def test_only_current_bound_authors_receive_votes_and_no_data_on_ordinary_transfer_ids(pair):
    r = pair
    r.b.exchange(r.cb, r.approval(1))
    query = request(r.a, r.ca)
    assert not r.b.handle(dict(event="request", contribution_id=digest("normal update")))
    unrelated = event(r.ca.author, query)
    unrelated["signal"]["contribution_id"] = digest("normal update")
    assert not r.b.handle(unrelated)
    deliver(r.b, "untrusted", query)
    for profiles in ({}, {r.ids[1]: r.profiles[r.ids[1]]},
                     {**r.profiles, r.ids[0]: dict(r.profiles[r.ids[0]], expires_at_unix_seconds=1)},
                     {**r.profiles, r.ids[1]: dict(r.profiles[r.ids[1]], holochain_agent_pubkey="other")},
                     {**r.profiles, r.ids[0]: dict(r.profiles[r.ids[0]], holochain_agent_pubkey=r.cb.author)}):
        r.b.update(profiles, r.seed)
        deliver(r.b, r.ca.author, query)
    assert not r.cb.sent
    r.b.update(r.profiles, r.seed)
    deliver(r.b, r.ca.author, query)
    assert len(r.cb.sent) == 1


def test_response_bound_to_sender_nonce_parent_policy_and_exact_kind(pair):
    r = pair
    r.b.exchange(r.cb, r.approval(1))
    deliver(r.b, r.ca.author, request(r.a, r.ca))
    reply = r.cb.sent.pop()
    deliver(r.a, "untrusted", reply)
    for change in (dict(sender=r.ids[0]), dict(recipient=r.ids[1]), dict(policy=digest("other policy")),
                   dict(parent=r.manifest["model_id"], generation=1), dict(request="0" * 32),
                   dict(domain="unrelated"), dict(kind="request"), dict(extra="data")):
        deliver(r.a, r.cb.author, dict(reply, **change))
        assert r.a.rows() == []
    r.a.update({}, r.seed)
    r.a.update(r.profiles, r.seed)
    deliver(r.a, r.cb.author, reply)
    assert r.a.rows() == []
    deliver(r.b, r.ca.author, request(r.a, r.ca))
    valid = r.cb.sent.pop()
    deliver(r.a, r.cb.author, valid)
    assert len(r.a.rows()) == 1
    # Reuse of the nonce cannot inject another phase later.
    deliver(r.a, r.cb.author, dict(valid, envelopes=[r.inventory(1, "inventory")]))
    assert len(r.a.rows()) == 1


def test_invalid_signatures_and_failed_or_incomplete_holdouts_never_enter_rows(pair):
    r = pair
    r.b.exchange(r.cb, r.approval(1))
    forged = deepcopy(r.approval(1))
    forged["approval"]["signature"] = "00" * 64
    failed = [dict(r.losses[0], candidate_loss=3.1), r.losses[1]]
    stale = dict(r.manifest, parent_model_id=digest("unrelated"))
    stale["model_id"] = _model_id(stale)
    malformed = r.inventory(1, "inventory")
    malformed["inventory"]["policy"]["max_contributors"] = 3
    for bad in (forged, malformed, r.approval(0), r.approval(1, individual={}),
                r.approval(1, score=failed), r.approval(1, stale),
                r.approval(1, individual={v: failed for v in r.contributors.values()})):
        deliver(r.b, r.ca.author, request(r.a, r.ca))
        reply = r.cb.sent.pop()
        deliver(r.a, r.cb.author, dict(reply, envelopes=[r.inventory(1, "reconciliation"), bad]))
        assert r.a.rows() == []
    with pytest.raises(ValueError):
        r.a.exchange(r.ca, r.approval(1))
    with pytest.raises(ValueError):
        r.a.exchange(r.ca, {"inventory": "x" * MAX_FRAME})
    with pytest.raises(ValueError):
        r.a.exchange(r.ca, r.approval(0, dict(r.manifest, run="unrelated local metadata")))


def test_conflicting_manifests_and_durable_inventory_equivocation_block_progress(pair):
    r = pair
    r.a.exchange(r.ca, r.approval(0))
    different = dict(r.manifest, weight_hash=digest("another child"))
    different["model_id"] = _model_id(different)
    r.b.exchange(r.cb, r.approval(1, different))
    deliver(r.b, r.ca.author, request(r.a, r.ca))
    deliver(r.a, r.cb.author, r.cb.sent.pop())
    with pytest.raises(ValueError, match="conflicting pilot manifests"):
        r.a.rows()
    r.b.exchange(r.cb, r.inventory(1, "inventory"))
    with pytest.raises(ValueError, match="conflicting signed"):
        r.b.exchange(r.cb, r.inventory(1, "inventory", {}))
    r.b.close()
    restarted = r.start(1)
    with pytest.raises(ValueError, match="conflicting signed"):
        restarted.exchange(r.cb, r.inventory(1, "inventory"))


def test_one_bounded_chunk_nonblocking_listener_and_no_new_grants(pair, monkeypatch):
    r = pair
    r.b.exchange(r.cb, r.approval(1))
    query = request(r.a, r.ca)
    for changes in (dict(total_chunks=2), dict(chunk_index=1), dict(chunk_index=False),
                    dict(bytes="bad-base64"), dict(bytes="x" * (MAX_FRAME * 2)), dict(type="manifest")):
        incoming = event(r.ca.author, query)
        incoming["signal"].update(changes)
        assert r.b.handle(incoming)
    r.b._queue.join()
    assert not r.cb.sent
    blocked, resume = Event(), Event()
    original = r.cb.call

    def wait(*args, **kwargs):
        blocked.set()
        assert resume.wait(3)
        return original(*args, **kwargs)

    monkeypatch.setattr(r.cb, "call", wait)
    try:
        assert r.b.handle(event(r.ca.author, query))
        assert blocked.wait(2)
        for _ in range(100):
            assert r.b.handle(event(r.ca.author, query))
        assert r.b._queue.qsize() == r.b._queue.maxsize == 8
    finally:
        resume.set()
    r.b._queue.join()
    assert len(r.cb.sent) == 1
    bridge = (Path(__file__).parents[1] / "holochain/client/bridge.mjs").read_text()
    block = bridge.split('if (input.operation === "pilot-vote-v1") {')[1].split('if (input.operation ===')[0]
    assert TARGET in block and "send_contribution_transfer_signal" in block
    assert "toRustByteVector" in block and "total_chunks: 1" in block


def test_expired_response_and_lost_transport_only_retry_at_next_poll(pair, monkeypatch):
    from velveteen import pilot_votes
    r = pair
    clock = SimpleNamespace(monotonic=lambda: 10, time=pilot_votes.time.time)
    monkeypatch.setattr(pilot_votes, "time", clock)
    r.b.exchange(r.cb, r.approval(1))
    deliver(r.b, r.ca.author, request(r.a, r.ca))
    clock.monotonic = lambda: 101
    deliver(r.a, r.cb.author, r.cb.sent.pop())
    assert not r.a.rows()
    attempts = []

    def lost(*args, **kwargs):
        attempts.append(kwargs["frame_json"])
        raise TimeoutError("simulated lost call")

    with monkeypatch.context() as patch:
        patch.setattr(r.ca, "call", lost)
        r.a.poll(r.ca)
        r.a._queue.join()
        assert len(attempts) == 1 and not r.a.rows()
    retry = request(r.a, r.ca)
    assert retry["request"] != json.loads(attempts[0])["request"]
    deliver(r.b, r.ca.author, retry)
    deliver(r.a, r.cb.author, r.cb.sent.pop())
    assert len(r.a.rows()) == 1


def test_refuse_unpinned_member_or_legacy_policy(pair):
    r = pair
    with pytest.raises(ValueError, match="schema 2"):
        PilotVotes(r.tmp_path / "unknown", r.policy, digest("unauthorized"))
    old = SyncPolicy(r.seed, r.policy.members, tuple(r.datasets))
    with pytest.raises(ValueError, match="schema 2"):
        PilotVotes(r.tmp_path / "legacy", old, r.ids[0])
