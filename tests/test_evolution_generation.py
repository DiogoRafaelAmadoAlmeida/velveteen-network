"""Local training with scripted Holochain profiles, DHT entries and transfer signals."""
import base64
from copy import deepcopy
import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import time

import pytest

from test_evolution import lab
from velveteen import enrollment as en, evolution_exchange, evolution_generation as reports, peer_transport as peer
from velveteen.dataset import canonical_json
from velveteen.identity import load_identity


def signal(frame, source="left"):
    return dict(event="transfer", from_agent=source, signal=dict(
        type="chunk", contribution_id=reports.TARGET, chunk_index=0, total_chunks=1,
        bytes=base64.b64encode(canonical_json(frame)).decode()))


@pytest.fixture
def net(lab):
    a, b = lab.head(), lab.head("right")
    entries, profiles, sent = [], [], []
    for head, source in ((a, "left"), (b, "right")):
        signed = peer._peer_profile(identity_path=head.identity, holochain_agent_pubkey=source)
        profiles.append(dict(profile=signed, holochain_agent_pubkey=source))

    def publish(entry, action):
        assert action == "dataset"
        entries.append(dict(contribution=entry, holochain_agent_pubkey="left"))
        return {"action_hash": "published"}

    def send(op, *, peers, contribution_id, frame_json):
        assert op == "evolution-generation-v1" and contribution_id == reports.TARGET
        assert peers == ["right"] and len(frame_json.encode()) <= reports.MAX_FRAME
        sent.append(json.loads(frame_json))

    client = SimpleNamespace(list_peer_profiles=lambda: profiles, local_agent_pubkey=lambda: "left",
                             publish_contribution=publish, list_contributions=lambda parent: entries,
                             list_datasets=lambda dataset: [], publish_dataset=lambda dataset: {"action_hash": "dataset"},
                             call=send)
    def fresh(head):
        return reports.GenerationReports(head.seed, head.agent, load_identity(head.identity), head.root / "shared", 15)

    def publish_current():
        return evolution_exchange.publish(a, a.read()["active"], a.root / "shared", client, lab.cancel)

    def poll(consumer, connected=None, records=None):
        if connected is None:
            connected = {a.agent} if consumer.own == b.agent else {b.agent}
        return consumer.poll(client, peer._profile_map(profiles), connected, entries if records is None else records)

    return SimpleNamespace(a=a, b=b, entries=entries, profiles=profiles, sent=sent, poll=poll, fresh=fresh, client=client, cancel=lab.cancel,
                           publish=publish_current, shared=a.root / "shared", left=fresh(a), right=fresh(b))


def test_new_idle_peer_sees_published_branch_without_adopting_or_training(net):
    n = net
    assert n.poll(n.right) == n.poll(n.left) == 0
    assert n.a.train(5, 1, n.cancel)["generation"] == 1
    assert n.a.train(5, 1, n.cancel)["generation"] == 2
    # A private checkpoint never creates a receipt or a public announcement.
    reports.restore_receipt(n.a, n.shared)
    assert n.poll(n.left) == 0 and not n.sent
    n.publish()
    assert n.poll(n.left, set()) == 2 and not n.sent
    assert n.poll(n.left) == 2 and len(n.sent) == 1
    assert n.right.handle(signal(n.sent[0]))
    assert n.poll(n.right, records=n.entries * 2) == 2  # one published update, two generations
    assert n.b.read()["active"]["generation"] == 0 and not n.b.read()["history"]
    assert not (n.b.root / "shared").exists()
    assert set(n.sent[0]["body"]) == {"agent", "seed", "checkpoint", "generation", "contribution", "update"}
    assert n.poll(n.right, set()) == n.poll(n.right) == 0


def test_upgraded_author_reconstructs_only_a_signed_retained_publication(net):
    n = net
    n.a.train(5, 1, n.cancel)
    n.publish()
    receipt = n.shared / reports.RECEIPT
    receipt.unlink()
    assert n.poll(n.left) == 0
    reports.restore_receipt(n.b, n.shared)
    assert not receipt.exists()
    reports.restore_receipt(n.a, n.shared)
    assert n.poll(n.fresh(n.a), records=[]) == 0  # pending storage alone is not a DHT publication
    assert n.poll(n.fresh(n.a)) == 1
    data = json.loads(receipt.read_bytes())
    data["body"]["generation"] = 1_000_000
    receipt.write_bytes(canonical_json(data))
    assert n.poll(n.left) == 0
    receipt.unlink()
    private = n.a.train(5, 1, n.cancel)
    reports.restore_receipt(n.a, n.shared)
    assert private["generation"] == 2 and n.poll(n.left) == 1
    assert n.sent[-1]["body"]["checkpoint"] == n.entries[0]["contribution"]["checkpoint_sha256"]
    assert private["checkpoint_id"] not in json.dumps(n.sent[-1])


def test_upgrade_skips_unindexed_upload_and_corrupt_retained_delta(net):
    n = net
    n.a.train(5, 1, n.cancel)
    n.publish()
    n.a.train(5, 1, n.cancel)
    interrupted = []

    def cancel_after_registration(entry, action):
        interrupted.append(dict(contribution=entry, holochain_agent_pubkey="left"))
        raise InterruptedError

    n.client.publish_contribution = cancel_after_registration
    with pytest.raises(InterruptedError):
        n.publish()
    receipt = n.shared / reports.RECEIPT
    receipt.unlink()
    reports.restore_receipt(n.a, n.shared)
    assert n.poll(n.left) == 1 and n.sent[-1]["body"]["generation"] == 1
    assert "fallbacks" not in json.dumps(n.sent[-1])
    assert n.poll(n.left, records=interrupted + n.entries) == 2
    assert n.poll(n.left, records=n.entries + interrupted) == 2
    # A matching name and a valid signature are insufficient without the retained bytes.
    cid = interrupted[0]["contribution"]["contribution_id"]
    path = n.shared / cid[7:] / "update.safetensors"
    path.write_bytes(b"x" * path.stat().st_size)
    receipt.unlink()
    reports.restore_receipt(n.a, n.shared)
    assert n.poll(n.left, records=n.entries + interrupted) == 1


def test_upgrade_after_a_merge_still_reports_only_the_authors_train_event(net):
    n = net
    first = n.a.train(3, 1, n.cancel)
    n.publish()
    later = n.b.train(20, 1, n.cancel)
    n.client.local_agent_pubkey = lambda: "right"

    def publish_remote(entry, action):
        n.entries.append(dict(contribution=entry, holochain_agent_pubkey="right"))
        return {"action_hash": "remote"}

    n.client.publish_contribution = publish_remote
    remote = n.b.root / "shared"
    cid = evolution_exchange.publish(n.b, later, remote, n.client, n.cancel)["contribution_id"]
    # Script arrival in the same transfer cache as a real Holochain download.
    peer.PeerBundleStore(n.shared).register(remote / cid[7:])
    merged = evolution_exchange.Exchange(n.a, n.shared).receive(n.client, n.cancel)
    assert merged["generation"] == 2 and n.a.read()["history"][-1]["body"]["action"] == "merge"
    (n.shared / reports.RECEIPT).unlink()
    reports.restore_receipt(n.a, n.shared)
    assert n.poll(n.left) == 1 and n.sent[-1]["body"]["checkpoint"] == first["checkpoint_id"]
    assert merged["checkpoint_id"] not in json.dumps(n.sent[-1])


def test_peer_loop_reports_before_first_download_and_clears_on_disconnect(net, monkeypatch):
    n = net
    n.a.train(5, 1, n.cancel)
    n.publish()
    assert n.poll(n.left) == 1
    received = Event()
    status = n.b.root / "network.json"

    def signals():
        yield json.dumps(signal(n.sent[0]))
        received.set()

    def probe(peers):
        assert peers == ["left"] and received.wait(5)
        return [True]

    def downloads(**kwargs):
        assert kwargs["indexed_records"] is n.entries
        live = json.loads(status.read_bytes())
        assert live["network_generation"] == 1 and live["connected_nodes"] == 2
        assert live["checkpoint_id"] == n.b.seed["checkpoint_id"]
        raise KeyboardInterrupt

    listener = SimpleNamespace(stdout=signals(), poll=lambda: None, terminate=lambda: None, wait=lambda timeout: 0)
    client = SimpleNamespace(list_peer_profiles=lambda: n.profiles, local_agent_pubkey=lambda: "right",
                             start_transfer_signal_listener=lambda: listener, list_contributions=lambda parent: n.entries,
                             probe_peers=probe, close=lambda: None)
    monkeypatch.setattr(peer, "sync_contributions", downloads)
    # Fail fast if an unrelated failure would start a second poll.
    monkeypatch.setattr(peer, "time", SimpleNamespace(time=time.time, sleep=lambda _: pytest.fail("unexpected retry")))
    peer.run_peer_node(identity_path=n.b.identity, base_run=n.b.seed_run, shared_dir=n.b.root / "shared",
                       incoming_dir=n.b.root / "in", network_status_file=status, open_network=True,
                       trusted_agent_ids=set(), holochain=client, evolution=True)
    assert "network_generation" not in json.loads(status.read_bytes())
    assert n.b.read()["active"]["generation"] == 0


def test_profiles_seed_checkpoint_freshness_and_signatures_are_mandatory(net, monkeypatch):
    n = net
    n.a.train(5, 1, n.cancel)
    n.publish()
    now = int(time.time())
    monkeypatch.setattr(reports, "time", SimpleNamespace(time=lambda: now))
    assert n.poll(n.left) == 1
    frame = n.sent[0]
    wrong = en.digest("other")

    def read(announcement, records=None, source="left"):
        right = n.fresh(n.b)
        assert right.handle(signal(announcement, source))
        return n.poll(right, records=records)

    assert read(frame) == 1
    assert read(frame, source="unbound") == 0
    assert read(frame, records=[]) == 0
    for field in ("agent_id", "parent_checkpoint_sha256", "checkpoint_sha256", "update_sha256",
                  "contribution_id", "tokenizer_id", "architecture_id"):
        bad = deepcopy(n.entries)
        bad[0]["contribution"][field] = wrong
        assert read(frame, bad) == 0
    assert read(frame, [dict(n.entries[0], holochain_agent_pubkey="wrong")]) == 0
    tampered = deepcopy(frame)
    tampered["body"]["generation"] += 1
    assert read(tampered) == 0
    for edits in (dict(generation=True), dict(generation=0), dict(generation=2**31),
                  dict(seed=wrong), dict(extra=0)):
        modified = dict(frame, body=dict(frame["body"], **edits))
        del modified["signature"]
        modified["signature"] = en.sign(n.left.key, reports.DOMAIN, modified)
        assert read(modified) == 0
    assert n.right.handle(signal(frame))
    assert n.poll(n.right) == 1
    for expires in (True, now, now - 1, now + reports.MAX_LEASE + 1):
        modified = dict(frame, expires=expires)
        del modified["signature"]
        modified["signature"] = en.sign(n.left.key, reports.DOMAIN, modified)
        assert read(modified) == 0
    assert read(dict(frame, expires=now + 10)) == 0  # expiration is covered by the signature
    now = frame["expires"]
    assert n.right.handle(signal(frame))
    assert n.poll(n.right) == 0  # replay does not refresh the original lease
    now = frame["issued"] - 31
    assert read(frame) == 0


def test_signed_lease_covers_sender_rotation_and_mismatched_refresh_intervals(net, monkeypatch):
    n = net
    n.a.train(5, 1, n.cancel)
    n.publish()
    now = int(time.time())
    monkeypatch.setattr(reports, "time", SimpleNamespace(time=lambda: now))
    profiles = peer._profile_map(n.profiles)
    old = {en.digest(i): dict(holochain_agent_pubkey=f"member-{i}") for i in range(reports.MAX_BATCH * 3)}
    n.left.previous = set(old)
    n.left.interval = 60
    frames = []

    def capture(op, **payload):
        assert "right" in payload["peers"]
        frames.append(json.loads(payload["frame_json"]))

    assert n.left.poll(SimpleNamespace(call=capture), profiles | old, set(old) | {n.b.agent}, n.entries) == 1
    assert n.right.handle(signal(frames[0])) and n.poll(n.right) == 1
    now += 4 * 60  # refresh across all 49 recipients takes at least four polls
    assert n.poll(n.right) == 1
    now = frames[0]["expires"]
    assert n.poll(n.right) == 0
    n.left.interval = 3600
    assert n.poll(n.left) == 1 and n.right.handle(signal(n.sent[-1]))
    assert n.poll(n.right) == 1
    now += 3600
    assert n.poll(n.right) == 1  # receiver polls every 15 seconds
    expired = dict(profiles)
    expired[n.a.agent] = dict(profiles[n.a.agent], expires_at_unix_seconds=now)
    assert n.right.poll(n.client, expired, {n.a.agent}, n.entries) == 0
    assert n.poll(n.right) == 0  # profile renewal alone cannot revive the expired report


def test_report_channel_and_status_are_bounded_and_separate(net, tmp_path):
    n = net
    event = signal({})
    assert not n.right.handle(dict(event, signal=dict(event["signal"], contribution_id=en.digest("model"))))
    for changes in (dict(type="manifest"), dict(chunk_index=False), dict(total_chunks=2),
                    dict(bytes="-" * (reports.MAX_FRAME * 2))):
        assert n.right.handle(dict(event, signal=dict(event["signal"], **changes)))
    assert not n.right.pending
    for i in range(reports.MAX_INBOX * 2):
        n.right.handle(dict(event, from_agent=str(i)))
    assert len(n.right.pending) == reports.MAX_INBOX
    assert n.poll(n.right) == 0
    status = tmp_path / "status.json"
    for online, generation in ((True, 5), (True, 0), (False, 5), (True, None)):
        peer._write_network_status(status, checkpoint_id=n.a.seed["checkpoint_id"], connected_nodes=1,
                                   poll_interval=15, online=online, network_generation=generation)
        assert json.loads(status.read_bytes()).get("network_generation") == (generation if online else None)
    bridge = (Path(__file__).parents[1] / "holochain/client/bridge.mjs").read_text()
    block = bridge.split('if (input.operation === "evolution-generation-v1") {')[1].split('if (input.operation ===')[0]
    assert reports.TARGET in block and reports.DOMAIN in block and "send_contribution_transfer_signal" in block
    assert f"> {reports.MAX_FRAME}" in block and f"> {reports.MAX_BATCH}" in block


def test_newcomer_has_priority_and_a_timeout_never_blocks_counting(net):
    n = net
    n.a.train(5, 1, n.cancel)
    n.publish()
    targets = []

    def offline(op, **payload):
        targets.append(payload["peers"])
        raise TimeoutError

    client = SimpleNamespace(call=offline)
    profiles = peer._profile_map(n.profiles)
    existing = {en.digest(i): dict(holochain_agent_pubkey=f"member-{i}") for i in range(reports.MAX_BATCH * 3)}
    for participants in (set(existing), set(existing) | {n.b.agent}):
        assert n.left.poll(client, profiles | existing, participants, n.entries) == 1
    assert len(targets) == 2 and all(len(set(batch)) == reports.MAX_BATCH for batch in targets)
    assert "right" not in targets[0] and "right" in targets[1]
