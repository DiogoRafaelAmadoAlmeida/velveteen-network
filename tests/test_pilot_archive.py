"""Offline tests for retention and Holochain backfill in the pilot peer."""

import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from safetensors.torch import save

from velveteen import peer_transport as peer
from velveteen.dataset import canonical_json, sha256_bytes
from velveteen.identity import agent_id_from_public_key, public_key_bytes


def signed_bundle(directory, value=1):
    directory.mkdir()
    key = Ed25519PrivateKey.generate()
    public = public_key_bytes(key)
    delta = save({"weights": torch.tensor([float(value)])})
    unsigned = {
        "schema_version": peer.CONTRIBUTION_SCHEMA, "kind": "velveteen-model-delta",
        "public_key": public.hex(), "agent_id": agent_id_from_public_key(public),
        "parent_checkpoint_id": "sha256:" + "1" * 64, "created_utc": "2026-12-01T00:00:00Z",
        "delta_sha256": sha256_bytes(delta), "delta_bytes": len(delta),
    }
    signature = key.sign(canonical_json(unsigned)).hex()
    cid = "sha256:" + sha256_bytes(canonical_json({"manifest": unsigned, "signature": signature}))
    manifest = canonical_json({**unsigned, "signature": signature, "contribution_id": cid})
    (directory / "manifest.json").write_bytes(manifest)
    (directory / "update.safetensors").write_bytes(delta)
    return cid, len(manifest) + len(delta)


def test_backfill_after_rotation_on_demand_and_after_restart(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    store = peer.PeerBundleStore(root)
    cid, _ = signed_bundle(tmp_path / "source")
    store.register(tmp_path / "source")
    active = root / cid[7:]
    assert store.get(cid) == active
    history = root / ".pilot-history"
    history.mkdir()
    archived = active.rename(history / active.name)
    original = Path.iterdir

    def checked_iterdir(path):
        assert path != history, "history must never be enumerated during peer discovery or lookup"
        return original(path)

    monkeypatch.setattr(Path, "iterdir", checked_iterdir)
    assert store.get(cid) == archived
    assert store.list() == []
    restarted = peer.PeerBundleStore(root)
    assert restarted.list() == []
    assert restarted.get(cid) == archived
    update = archived / "update.safetensors"
    update.write_bytes(bytes(update.stat().st_size))
    assert restarted.get(cid) is None


def test_backfill_rejects_mismatched_names_and_symlinks(tmp_path):
    root = tmp_path / "shared"
    store = peer.PeerBundleStore(root)
    source = tmp_path / "source"
    cid, _ = signed_bundle(source)
    other, _ = signed_bundle(tmp_path / "other", value=2)
    history = root / ".pilot-history"
    history.mkdir()
    wrong = source.rename(history / other[7:])
    assert store.get(other) is None
    assert store.get("../" + other[7:]) is None
    assert store.get("sha256:" + "0" * 63 + "/") is None
    target = history / cid[7:]
    target.symlink_to(wrong, target_is_directory=True)
    assert store.get(cid) is None
    target.unlink()
    wrong.rename(target)
    outside = history.rename(tmp_path / "outside")
    history.symlink_to(outside, target_is_directory=True)
    assert store.get(cid) is None


def test_stale_active_cache_rechecks_replaced_bundle(tmp_path):
    store = peer.PeerBundleStore(tmp_path / "shared")
    cid, _ = signed_bundle(tmp_path / "source")
    store.register(tmp_path / "source")
    cached = store.get(cid)
    cached.rename(tmp_path / "saved")
    signed_bundle(cached, value=2)
    assert store.get(cid) is None


def test_optional_larger_local_store_preserves_prior_offers(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    monkeypatch.delenv("VELVETEEN_SHARED_STORAGE_MIB", raising=False)
    assert peer._shared_storage_limit() == 512 * 1024**2
    for bad in ("4096", "0", "-1", "2GiB"):
        monkeypatch.setenv("VELVETEEN_SHARED_STORAGE_MIB", bad)
        with pytest.raises(ValueError, match="512 or 2048"):
            peer._shared_storage_limit()
    cid, size = signed_bundle(tmp_path / "first")
    next_id, _ = signed_bundle(tmp_path / "second")
    monkeypatch.setattr(peer, "MAX_SHARED_BYTES", size)
    store = peer.PeerBundleStore(root)
    store.register(tmp_path / "first")
    with pytest.raises(ValueError, match="storage limit"):
        store.register(tmp_path / "second")
    monkeypatch.setenv("VELVETEEN_SHARED_STORAGE_MIB", "2048")
    monkeypatch.setattr(peer, "MAX_SHARED_BYTES", peer._shared_storage_limit())
    assert peer.MAX_SHARED_BYTES == 2 * 1024**3 and peer.MAX_INCOMING_BYTES == 512 * 1024**2
    peer.PeerBundleStore(root).register(tmp_path / "second")
    restarted = peer.PeerBundleStore(root)
    for key in (cid, next_id):
        assert restarted.get(key) == root / key[7:]


def test_shared_storage_budget_includes_every_manifest(tmp_path, monkeypatch):
    root = tmp_path / "shared"
    store = peer.PeerBundleStore(root)
    _, first = signed_bundle(tmp_path / "first")
    cid, second = signed_bundle(tmp_path / "second")
    store.register(tmp_path / "first")
    monkeypatch.setattr(peer, "MAX_SHARED_BYTES", first + second - 1)
    with pytest.raises(ValueError, match="storage limit"):
        store.register(tmp_path / "second")
    assert not (root / cid[7:]).exists()
    monkeypatch.setattr(peer, "MAX_SHARED_BYTES", first + second)
    store.register(tmp_path / "second")
    monkeypatch.setattr(peer, "MAX_SHARED_BYTES", first + second - 1)
    with pytest.raises(ValueError, match="storage limit"):
        store.refresh()
    with pytest.raises(ValueError, match="storage limit"):
        peer.PeerBundleStore(root)


def test_directory_lease_excludes_other_processes_and_releases_on_error(tmp_path):
    probe = """
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY | os.O_DIRECTORY)
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(7)
"""
    def competing_writer():
        return subprocess.run([sys.executable, "-c", probe, str(tmp_path)], timeout=5).returncode

    with pytest.raises(RuntimeError, match="interrupted"):
        with peer.shared_lease(tmp_path), peer.shared_lease(tmp_path):
            assert competing_writer() == 7
            with pytest.raises(BlockingIOError), peer.shared_lease(tmp_path, exclusive=True):
                pytest.fail("rotation should be deferred")
            raise RuntimeError("interrupted")
    assert competing_writer() == 0
    link = tmp_path / "alias"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(OSError), peer.shared_lease(link, exclusive=True):
        pytest.fail("a symlink cannot designate the lease root")


def sender(root):
    inbox = peer.PeerTransferInbox.__new__(peer.PeerTransferInbox)
    inbox.store = peer.PeerBundleStore(root)
    inbox._lock = threading.RLock()
    inbox._serving_transfers = set()
    inbox._acknowledged = set()
    inbox._serve_slots = threading.BoundedSemaphore(1)
    inbox._peer_profile = Mock(return_value={"agent_id": "trusted"})
    inbox.holochain = Mock()
    inbox.holochain.push_contribution_transfer.return_value = {}
    inbox.holochain.retry_contribution_transfer_ack.return_value = {}
    return inbox


def test_sender_pins_lookup_through_final_ack_and_releases_slot(tmp_path):
    root = tmp_path / "shared"
    inbox = sender(root)
    cid, _ = signed_bundle(tmp_path / "source")
    inbox.store.register(tmp_path / "source")
    cached = inbox.store.get(cid)
    history = root / ".pilot-history"
    history.mkdir()
    event = {"event": "request", "from_agent": "remote", "contribution_id": cid}
    retrying, finish = threading.Event(), threading.Event()
    original = inbox.store.get
    calls = []

    def lookup(contribution_id):
        calls.append(threading.current_thread())
        with pytest.raises(BlockingIOError), peer.shared_lease(root, exclusive=True):
            pytest.fail("lookup must already hold the transfer lease")
        return original(contribution_id)

    def wait_for_ack(*args):
        if not inbox.holochain.retry_contribution_transfer_ack.called:
            return False
        retrying.set()
        return finish.wait(5)

    inbox.store.get = lookup
    inbox._wait_for_transfer_ack = wait_for_ack
    with peer.shared_lease(root, exclusive=True):
        inbox.handle_event(event)
        archived = cached.rename(history / cached.name)
    try:
        assert retrying.wait(5)
        assert len(calls) == 1 and calls[0] is not threading.current_thread()
        for operation in (inbox.holochain.push_contribution_transfer, inbox.holochain.retry_contribution_transfer_ack):
            assert operation.call_args.kwargs["bundle_dir"] == archived
        inbox.handle_event(event)
        assert len(calls) == 1
        with pytest.raises(BlockingIOError), peer.shared_lease(root, exclusive=True):
            pytest.fail("the retry still needs its manifest")
    finally:
        finish.set()
    assert inbox._serve_slots.acquire(timeout=5)
    inbox._serve_slots.release()
    assert not inbox._serving_transfers
    with peer.shared_lease(root, exclusive=True):
        assert archived.is_dir()


@pytest.mark.parametrize("available", [True, False])
def test_missing_or_interrupted_transfer_releases_sender_and_lease(tmp_path, available):
    root = tmp_path / "shared"
    inbox = sender(root)
    cid, _ = signed_bundle(tmp_path / "source")
    if available:
        inbox.store.register(tmp_path / "source")
    inbox.holochain.push_contribution_transfer.side_effect = OSError("interrupted push")
    inbox.handle_event({"event": "request", "from_agent": "remote", "contribution_id": cid})
    assert inbox._serve_slots.acquire(timeout=5)
    inbox._serve_slots.release()
    assert inbox.holochain.push_contribution_transfer.called is available
    with peer.shared_lease(root, exclusive=True):
        assert not inbox._serving_transfers and not inbox._acknowledged
