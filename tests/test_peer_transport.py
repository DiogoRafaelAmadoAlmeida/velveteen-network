from __future__ import annotations

import secrets
import time
from types import SimpleNamespace

from velveteen.identity import create_identity, load_identity
from velveteen.peer_transport import PeerBundleStore, PeerRuntime, _request_bytes


def _signed_status_request(identity_path, agent_id: str, holochain_agent: str):
    timestamp = str(int(time.time()))
    nonce = secrets.token_hex(24)
    signature = load_identity(identity_path).sign(
        _request_bytes("GET", "/v1/status", timestamp, nonce, agent_id, holochain_agent)
    ).hex()
    return SimpleNamespace(headers={
        "X-Velveteen-Agent": agent_id,
        "X-Velveteen-Holochain-Agent": holochain_agent,
        "X-Velveteen-Timestamp": timestamp,
        "X-Velveteen-Nonce": nonce,
        "X-Velveteen-Signature": signature,
    })


def test_closed_peer_accepts_own_signed_request_but_rejects_untrusted_agent(tmp_path):
    own_identity_path = tmp_path / "own.ed25519"
    other_identity_path = tmp_path / "other.ed25519"
    own = create_identity(own_identity_path)
    other = create_identity(other_identity_path)
    own_holochain_agent = "holochain-agent-own"
    other_holochain_agent = "holochain-agent-other"
    profiles = {
        own["agent_id"]: {
            "agent_id": own["agent_id"],
            "signing_public_key": own["public_key"],
            "holochain_agent_pubkey": own_holochain_agent,
        },
        other["agent_id"]: {
            "agent_id": other["agent_id"],
            "signing_public_key": other["public_key"],
            "holochain_agent_pubkey": other_holochain_agent,
        },
    }
    runtime = PeerRuntime(
        identity_path=own_identity_path,
        own_agent_id=own["agent_id"],
        own_holochain_agent_pubkey=own_holochain_agent,
        trusted_agent_ids=set(),
        open_network=False,
        profiles=profiles,
        store=PeerBundleStore(tmp_path / "shared"),
        base_checkpoint_id="sha256:" + "a" * 64,
    )

    own_request = _signed_status_request(own_identity_path, own["agent_id"], own_holochain_agent)
    other_request = _signed_status_request(other_identity_path, other["agent_id"], other_holochain_agent)

    assert runtime.authenticate(own_request, "/v1/status", "GET")
    assert not runtime.authenticate(other_request, "/v1/status", "GET")
