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


def test_profile_lookup_retries_only_transient_iroh_timeouts(tmp_path, monkeypatch):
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

    for error, attempts in [(timeout, 3), (RuntimeError("InvalidTokenError"), 1)]:
        call.reset_mock()
        call.side_effect = error
        with pytest.raises(RuntimeError, match=str(error).split(" (")[0]):
            client.list_peer_profiles()
        assert call.call_count == attempts
