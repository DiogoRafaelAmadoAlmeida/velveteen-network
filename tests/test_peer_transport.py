from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from velveteen.holochain_bridge import HolochainClient
from velveteen.identity import create_identity
from velveteen.peer_transport import PeerTransferInbox, _peer_profile, _profile_map


def _record(profile: dict[str, object], author: str) -> dict[str, object]:
    return {
        "profile": profile,
        "holochain_agent_pubkey": author,
        "action_hash": "test-action-hash",
    }


def test_closed_peer_accepts_only_allowlisted_holochain_bound_profiles(tmp_path):
    own_identity_path = tmp_path / "own.ed25519"
    other_identity_path = tmp_path / "other.ed25519"
    own = create_identity(own_identity_path)
    other = create_identity(other_identity_path)
    own_holochain_agent = "holochain-agent-own"
    other_holochain_agent = "holochain-agent-other"
    own_profile = _peer_profile(
        identity_path=own_identity_path,
        holochain_agent_pubkey=own_holochain_agent,
    )
    other_profile = _peer_profile(
        identity_path=other_identity_path,
        holochain_agent_pubkey=other_holochain_agent,
    )
    tampered_profile = dict(other_profile)
    tampered_profile["signing_proof"] = "0" * 128
    mismatched_author = _record(own_profile, "holochain-agent-spoof")
    records = [
        _record(own_profile, own_holochain_agent),
        _record(other_profile, other_holochain_agent),
        _record(tampered_profile, other_holochain_agent),
        mismatched_author,
    ]

    profiles = _profile_map(records, now=int(time.time()))
    assert set(profiles) == {own["agent_id"], other["agent_id"]}

    inbox = PeerTransferInbox.__new__(PeerTransferInbox)
    inbox._lock = threading.RLock()
    inbox._profile_cache = {}
    inbox._profile_cache_until = 0.0
    inbox.holochain = SimpleNamespace(list_peer_profiles=lambda: records)
    inbox.open_network = False
    inbox.trusted_agent_ids = {own["agent_id"]}

    assert inbox._peer_profile(own_holochain_agent)["agent_id"] == own["agent_id"]
    assert inbox._peer_profile(other_holochain_agent) is None
    assert inbox._peer_profile("holochain-agent-spoof") is None


def test_profile_lookup_retries_only_transient_iroh_failures(tmp_path, monkeypatch):
    token = tmp_path / "app.token"
    token.write_text("dGVzdC10b2tlbg==")
    token.chmod(0o600)
    client = HolochainClient(admin_url="ws://localhost", app_url="ws://localhost", token_file=token)
    delays = []
    monkeypatch.setattr("velveteen.holochain_bridge.time.sleep", delays.append)
    timeout = RuntimeError("iroh connect timed out (src: deadline has elapsed)")
    records = [{"action_hash": "test-profile"}]
    call = Mock(side_effect=[timeout, timeout, records])
    monkeypatch.setattr(client, "call", call)
    assert client.list_peer_profiles() == records
    assert delays == [1, 2]

    from velveteen.holochain_bridge import read_index
    unavailable = RuntimeError("get_links: iroh send skipped: peer is marked unresponsive (src: None)")
    call.side_effect = [unavailable, records]
    assert client.list_peer_profiles() == records
    call.side_effect = [unavailable, []]
    assert read_index(client, "list-generation-votes", parent_model_id="test") == []
    call.reset_mock()
    with pytest.raises(ValueError, match="not a retryable"):
        read_index(client, "publish-generation-vote")
    assert not call.called
    for error, attempts in [(timeout, 3), (unavailable, 3), (RuntimeError("InvalidTokenError"), 1)]:
        call.reset_mock()
        call.side_effect = error
        with pytest.raises(RuntimeError, match=str(error).split(" (")[0]):
            client.list_peer_profiles()
        assert call.call_count == attempts


def test_cold_profile_session_retries_are_bounded_and_read_only(monkeypatch):
    from velveteen.holochain_bridge import read_index
    delays = []
    monkeypatch.setattr("velveteen.holochain_bridge.time.sleep", delays.append)
    client = Mock()
    timeout = TimeoutError("Holochain session request timed out")
    client.call.side_effect = [timeout, timeout, []]
    assert read_index(client, "profiles-by-id", agent_ids=["one"]) == []
    assert delays == [1, 2] and client.call.call_count == 3
    for call in client.call.call_args_list:
        assert call.args == ("profiles-by-id",) and call.kwargs == {"agent_ids": ["one"]}
    client.call.side_effect = timeout
    for op, attempts in (("profiles-by-id", 3), ("discovery-page-v1", 1), ("keyed-profile-v1", 0)):
        client.call.reset_mock()
        with pytest.raises(TimeoutError if attempts else ValueError):
            read_index(client, op)
        assert client.call.call_count == attempts


def test_peer_session_rotates_tokens_and_recovers_after_failure(tmp_path, monkeypatch):
    import os
    import shutil
    from velveteen import holochain_bridge

    if not shutil.which("node"):
        pytest.skip("Node.js bridge required")
    script = tmp_path / "session.mjs"
    script.write_text("""
        import {createInterface} from "node:readline";
        const lines = createInterface({input: process.stdin});
        let token;
        for await (const line of lines) {
            const msg = JSON.parse(line);
            if (!token) { token = msg.app_token; continue; }
            if (msg.fail) process.exit(1);
            if (!msg.stall) console.log(JSON.stringify({result: [token, process.pid, msg.data?.length]}));
        }
    """)
    monkeypatch.setattr(holochain_bridge, "_bridge_script", lambda: script)
    token = tmp_path / "token"
    holochain_bridge.write_secret_file(token, "b2xk")
    client = HolochainClient(admin_url="ws://localhost", app_url="ws://localhost", token_file=token,
                             checkpoint_sync=True)
    try:
        before, pid, _ = client.call("list-peer-profiles")
        assert before == "b2xk"
        assert client.call("checkpoint-message", data="a" * 350000) == [before, pid, 350000]
        holochain_bridge.write_secret_file(tmp_path / "new", "bmV3")
        os.replace(tmp_path / "new", token)
        after, fresh, _ = client.call("list-peer-profiles")
        assert after == "bmV3" and fresh != pid
        with pytest.raises(RuntimeError, match="closed"):
            client.call("list-peer-profiles", fail=True)
        assert client.call("list-peer-profiles")[1] != fresh
        with pytest.raises(TimeoutError):
            client.session.request({"app_token": after}, {"stall": True}, timeout=0.1)
        assert client.session.process is None
    finally:
        client.close()


def test_peer_presence_is_batched_and_counts_only_reachable_members():
    from velveteen.peer_transport import _connected_agents

    profiles = {str(i): {"holochain_agent_pubkey": f"key-{i}"} for i in range(35)}
    client = Mock()
    client.probe_peers.side_effect = lambda keys: [k in {"key-2", "key-34"} for k in keys]
    assert _connected_agents(profiles=profiles, trusted_agent_ids=set(), own_agent_id="0",
                             open_network=True, holochain=client) == {"2", "34"}
    assert [len(call.args[0]) for call in client.probe_peers.call_args_list] == [16, 16, 2]
