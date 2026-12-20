"""Standalone dashboard storage and scheduling, using disposable signed bundles."""
import os
from threading import Event
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from test_pilot_archive import signed_bundle
from velveteen import federation, pacing, peer_transport as peer, pilot_storage as disk, server
from velveteen.holochain_bridge import HolochainClient
from velveteen.server import ContributionService, RequestError


@pytest.fixture
def publication(tmp_path):
    output, shared = tmp_path / "out", tmp_path / "shared"
    output.mkdir()
    original = output / "1234-1"
    cid, size = signed_bundle(original)
    store = peer.PeerBundleStore(shared)
    author = store.register(original)["agent_id"]
    manager = disk.PilotStorage(output, shared, author, standalone=True)
    return SimpleNamespace(**locals())


def pressure(p, monkeypatch):
    # Force exactly one eviction to fit the next bundle under a small test budget.
    monkeypatch.setattr(peer, "MAX_SHARED_BYTES", disk.MAX_MANIFEST_BYTES + 4096 + 100)


def test_confirmed_publication_uses_one_tensor_and_survives_restart_and_rotation(publication, monkeypatch):
    p = publication
    original = p.original / "update.safetensors"
    shared = p.store.get(p.cid) / original.name
    assert not original.samefile(shared)
    p.manager.confirmed(p.original, p.cid)
    assert original.samefile(shared)
    pressure(p, monkeypatch)
    store = disk.PilotStorage(p.output, p.shared, p.author, standalone=True)
    # Older peer software cannot backfill, and a live sender pins all paths.
    assert "updated peer" in store.prepare(100).blocked
    with peer.shared_lease(store.history):
        with peer.shared_lease(p.shared):
            assert store.prepare(100).blocked and shared.exists()
        report = store.prepare(100)
        assert not report.blocked and report.storage["retired"] == 1
        assert report.storage["used_bytes"] == 0 and report.storage["history_bytes"] == p.size
        assert report.storage["archived"] == 1 and not shared.exists()
        assert store.prepare(100) == report
    path = p.store.get(p.cid)
    assert path == store.history / p.cid[7:]
    assert (path / original.name).samefile(original)
    assert peer._bundle_manifest(p.original, verify_delta=True) == peer._bundle_manifest(path, verify_delta=True)


@pytest.mark.parametrize("kind", ["unconfirmed", "foreign", "tampered", "traversal", "symlink", "cross_device"])
def test_unowned_or_unverifiable_files_are_never_rotated(publication, monkeypatch, kind):
    p = publication
    path = p.store.get(p.cid)
    marker = p.manager.receipts / path.name
    if kind == "cross_device":
        def unsupported(*args, **kwargs):
            raise OSError("no hard links")
        monkeypatch.setattr(os, "link", unsupported)
    if kind != "unconfirmed":
        p.manager.confirmed(p.original, p.cid)
    if kind == "foreign":
        p.manager.agent = "sha256:" + "0" * 64
    elif kind == "tampered":
        (p.original / "manifest.json").write_text("{}")
    elif kind == "traversal":
        marker.write_text("../1234-1")
    elif kind == "symlink":
        marker.unlink()
        marker.symlink_to(p.original / "manifest.json")
    elif kind in ("cross_device", "unconfirmed"):
        assert not marker.exists()
        assert not (p.original / "update.safetensors").samefile(path / "update.safetensors")
    pressure(p, monkeypatch)
    with peer.shared_lease(p.manager.history):
        assert p.manager.prepare(100).blocked
    assert not list(p.manager.history.iterdir())
    assert peer._bundle_manifest(path, verify_delta=True)["contribution_id"] == p.cid


def test_registry_and_candidate_directories_are_exempt(publication, monkeypatch):
    p = publication
    protected = disk.PilotStorage(p.output, p.shared, p.author, standalone=False)
    protected.confirmed(p.original, p.cid)
    assert not list(p.manager.receipts.iterdir())
    pressure(p, monkeypatch)
    with peer.shared_lease(p.manager.history):
        assert protected.prepare(100).blocked
    assert p.store.get(p.cid) == p.shared / p.cid[7:]


def test_forecast_keeps_temporary_space_and_caps_history(publication, monkeypatch):
    p = publication
    with monkeypatch.context() as m:
        m.setattr(disk, "HISTORY_BYTES", p.size + disk.MAX_MANIFEST_BYTES)
        assert "history" in p.manager.prepare(100).blocked
    with monkeypatch.context() as m:
        m.setattr(disk.shutil, "disk_usage", lambda _: SimpleNamespace(free=disk.DISK_RESERVE + 200))
        assert "disk" in p.manager.prepare(100).blocked
    assert not p.manager.prepare(100).blocked
    assert peer._bundle_manifest(p.original, verify_delta=True)["contribution_id"] == p.cid


@pytest.fixture
def service(tmp_path, monkeypatch):
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    (tmp_path / "metadata.json").write_text('{"checkpoint_id":"fixture"}')
    service = ContributionService(
        base_run=tmp_path, dataset_dir=tmp_path, identity_path=tmp_path / "key",
        admin_url="ws://127.0.0.1:8001", app_url="ws://127.0.0.1:8002",
        token_file=tmp_path / "app.token", role_name="velveteen",
        output_dir=tmp_path / "out", shared_dir=tmp_path / "shared",
        agent_name="isolated", steps=10, num_threads=2)
    service._client = Mock(return_value=Mock())
    monkeypatch.setattr(peer, "peer_registration_status", lambda **kw: {"status": "connected", "agent_id": "test"})
    pacer = pacing.AdaptivePacer(sample=pacing.ResourceSample)
    monkeypatch.setattr(pacing, "AdaptivePacer", lambda: pacer)
    return service


def wait_phase(service, phase):
    end = time.monotonic() + 3
    while time.monotonic() < end:
        job = service.status()["job"]
        if job["phase"] == phase:
            return job
        assert job["status"] != "failed", job
        time.sleep(.005)
    pytest.fail(f"worker did not reach {phase}: {job}")


def test_resource_wait_keeps_stop_available_and_writes_nothing(service, monkeypatch):
    create, publish = Mock(), Mock()
    monkeypatch.setattr(federation, "create_contribution", create)
    monkeypatch.setattr(peer, "publish_contribution_bundle", publish)
    monkeypatch.setattr(disk.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    session = service.start()
    try:
        job = wait_phase(service, "resource_wait")
        assert 0 < job["remaining_seconds"] <= 30 and "disk" in job["wait_reason"]
        assert "_round_deadline" not in job
        with service._lock:
            service._round_deadline -= 1
        assert service.status()["job"]["remaining_seconds"] < job["remaining_seconds"]
        assert job["rounds_shared"] == 0
        with pytest.raises(RequestError):
            service.start()
        with pytest.raises(RequestError):
            service.stop("stale")
    finally:
        stopping = service.stop(session["id"])
    assert "wait_reason" not in stopping and "remaining_seconds" not in stopping
    final = wait_phase(service, "cancelled")
    assert "remaining_seconds" not in final and "interval_seconds" not in final
    create.assert_not_called()
    publish.assert_not_called()
    service._client.return_value.close.assert_called_once()


@pytest.mark.parametrize("stop_during_upload", [False, True])
def test_slow_upload_finishes_before_next_round_without_a_delay(service, monkeypatch, stop_during_upload):
    cid = "sha256:" + "1" * 64
    uploading, uploaded, second, release = Event(), Event(), Event(), Event()
    clock = Mock(wraps=time)
    clock.monotonic.return_value = 100
    clock.sleep.side_effect = AssertionError("unexpected sleep")
    monkeypatch.setattr(server, "time", clock)
    order = []

    def create(**kwargs):
        order.append("train")
        if len(order) == 1:
            clock.monotonic.return_value += 120
            return {"contribution_id": cid}
        second.set()
        assert release.wait(5)
        raise InterruptedError

    def publish(**kwargs):
        order.append("sharing")
        uploading.set()
        assert uploaded.wait(5)
        clock.monotonic.return_value += 90
        order.append("published")
        return {"contribution_id": cid}

    monkeypatch.setattr(federation, "create_contribution", create)
    monkeypatch.setattr(peer, "publish_contribution_bundle", publish)
    monkeypatch.setattr(disk.PilotStorage, "confirmed", lambda *_: order.append("confirmed"))
    session = service.start()
    try:
        assert uploading.wait(5)
        assert order == ["train", "sharing"] and service.status()["job"]["rounds_shared"] == 0
        with pytest.raises(RequestError):
            service.start()
        wait = Mock(side_effect=AssertionError("unexpected wait after publication"))
        monkeypatch.setattr(service._cancel_training, "wait", wait)
        if stop_during_upload:
            service.stop(session["id"])
        uploaded.set()
        if not stop_during_upload:
            assert second.wait(5), service.status()["job"]
            job = service.status()["job"]
            assert job["phase"] == "training" and job["rounds_shared"] == 1
            assert job["contribution_id"] == cid
            assert not {"interval_seconds", "wait_reason", "remaining_seconds"}.intersection(job)
            service.stop(session["id"])
        assert service._cancel_training.is_set()
    finally:
        service._cancel_training.set()
        uploaded.set()
        release.set()
    assert wait_phase(service, "cancelled")["rounds_shared"] == 1
    assert order == ["train", "sharing", "published", "confirmed"] + ([] if stop_during_upload else ["train"])
    wait.assert_not_called()
    clock.sleep.assert_not_called()
    service._client.assert_called_once_with(contribution_session=True)
    service._client.return_value.close.assert_called_once()


def test_publication_session_keeps_credentials_and_never_retries_writes(tmp_path, monkeypatch):
    token = tmp_path / "app.token"
    token.write_text("ZGlzcG9zYWJsZQ==")
    token.chmod(0o600)
    client = HolochainClient(admin_url="ws://localhost", app_url="ws://localhost", token_file=token,
                             contribution_session=True)
    session = client.contribution_session = Mock()
    session.request.side_effect = RuntimeError("interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        client.publish_contribution({}, "fixture")
    session.request.assert_called_once()
    config, request = session.request.call_args.args
    assert config["operation"] == "contribution-session-v1"
    assert config["signing_credentials_file"] == str(token.with_suffix(".signing.token"))
    assert request["operation"] == "publish-contribution"
    single = Mock(return_value="single")
    monkeypatch.setattr("velveteen.holochain_bridge.call_holochain", single)
    assert client.call("list-generation-votes") == "single"
    single.assert_called_once()
    client.close()
    session.close.assert_called_once()


def test_rechecks_after_hot_start_and_stop_during_training_prevents_publication(service, monkeypatch):
    decisions = iter((pacing.Pace(.03, "Hot CPU", True), pacing.Pace(2, "Ready", False)))
    sample = Mock(side_effect=lambda **kw: next(decisions))
    monkeypatch.setattr(pacing, "AdaptivePacer", lambda: SimpleNamespace(decision=sample))
    training, release = Event(), Event()

    def create(**kwargs):
        assert sample.call_count == 2
        training.set()
        assert release.wait(3)
        return {"contribution_id": "sha256:" + "1" * 64}

    publish = Mock()
    monkeypatch.setattr(federation, "create_contribution", create)
    monkeypatch.setattr(peer, "publish_contribution_bundle", publish)
    job = service.start()
    try:
        assert training.wait(3)
        working = service.status()["job"]
        assert working["phase"] == "training" and "remaining_seconds" not in working
        service.stop(job["id"])
    finally:
        release.set()
    assert wait_phase(service, "cancelled")["rounds_shared"] == 0
    publish.assert_not_called()


def test_failed_publication_never_qualifies_for_archiving_or_automatic_replay(service, monkeypatch):
    monkeypatch.setattr(federation, "create_contribution", Mock(return_value={"contribution_id": "sha256:" + "1" * 64}))
    publish = Mock(side_effect=RuntimeError("ambiguous conductor response"))
    confirmed = Mock()
    monkeypatch.setattr(peer, "publish_contribution_bundle", publish)
    monkeypatch.setattr(disk.PilotStorage, "confirmed", confirmed)
    service.start()
    job = wait_phase(service, "failed")
    assert job["rounds_shared"] == 0 and "remaining_seconds" not in job
    assert "conductor" in job["message"]
    publish.assert_called_once()
    confirmed.assert_not_called()
