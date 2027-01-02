"""Offline checks for the native payload builder. No conductor, registry or downloads."""
from hashlib import sha256
import json
import subprocess
import sys

import pytest

from desktop import build_payload as payload, runtime
from velveteen.dataset import prepare_dataset


@pytest.mark.parametrize("target,page", [(("linux", "x86_64"), "index"), (("darwin", "arm64"), "macos")])
def test_desktop_pins_match_pilot_installation(target, page, tmp_path):
    html = (payload.ROOT / "docs" / f"{page}.html").read_text()
    pins = payload.TARGETS[target]
    assert payload.PILOT_SHA in html and payload.HAPP_SHA in html
    for name in ("hc", "holochain"):
        assert f"{name}-{pins['triple']}" in html and pins[name] in html
    source = payload.ROOT / "data/examples"
    description = json.loads((source / "seed.provenance.json").read_text())
    manifest = prepare_dataset(source / "seed.txt", tmp_path, description["source"], description["license"])
    assert manifest["dataset_id"] == payload.TRAIN_ID != payload.EVAL_ID


def test_desktop_source_selection(tmp_path):
    stage = tmp_path / "Velveteen payload"
    payload.application(stage)
    selected = {file.relative_to(stage).as_posix() for file in stage.rglob("*") if file.is_file()}
    assert {"runtime.py", "src/velveteen/server.py", "src/velveteen/static/index.html",
            "src/velveteen/evolution_generation.py", "src/velveteen/parallel_pool.py", "src/velveteen/shared_history.py",
            "src/velveteen/layer_delta.py", "src/velveteen/reader_totals.py", "src/velveteen/learning_health.py",
            "src/velveteen/weight_archive.py",
            "src/velveteen/shared_model.py", "src/velveteen/study_guard.py", "src/velveteen/network_retention.py",
            "src/velveteen/book_queue.py", "src/velveteen/book_progress.py",
            "src/velveteen/static/parallel.html", "src/velveteen/static/parallel.js", "src/velveteen/static/parallel.css",
            "holochain/client/bridge.mjs", "holochain/happ/velveteen_network.happ"} <= selected
    assert {item.split("/")[0] for item in selected} == {"runtime.py", "src", "licenses", "holochain"}
    assert all("node_modules" not in name and "__pycache__" not in name for name in selected)
    bundles = {name: sha256((stage / name).read_bytes()).hexdigest() for name in selected if name.endswith(".happ")}
    assert bundles == {"holochain/happ/velveteen_network.happ": runtime.HAPP_SHA256,
                       "holochain/happ/velveteen_sync.happ": runtime.SYNC_HAPP_SHA256}
    assert runtime.SYNC_HAPP_SHA256 == payload.SYNC_HAPP_SHA != payload.HAPP_SHA


def test_desktop_rejects_replaced_sources_and_unsafe_output(tmp_path, monkeypatch):
    monkeypatch.setattr(payload, "ROOT", tmp_path)
    private = tmp_path / "private"
    private.mkdir()
    key = private / "identity.ed25519"
    key.write_text("test-only sentinel")
    alias = tmp_path / "link"
    alias.symlink_to(private, target_is_directory=True)
    for output in (private, alias, key):
        with pytest.raises(ValueError, match="new or empty"):
            payload.build(output)
    with pytest.raises(ValueError, match="regular source file"):
        payload.copy_source("link/identity.ed25519", tmp_path / "copy")
    assert key.read_text() == "test-only sentinel"
    assert not (tmp_path / "copy").exists()


def test_desktop_fails_closed_on_corrupt_cached_download(tmp_path):
    file = tmp_path / "asset"
    file.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        payload.download(tmp_path, "https://example.invalid/asset", sha256(b"expected").hexdigest(), tmp_path)
    assert file.read_bytes() == b"modified"


def test_desktop_rejects_unlocked_transitive_wheels(tmp_path):
    metadata = tmp_path / "example-1.dist-info/METADATA"
    metadata.parent.mkdir()
    metadata.write_text("Metadata-Version: 2.1\nName: unexpected-extra\nVersion: 1.0\n")
    with pytest.raises(ValueError, match="unlocked dependency"):
        payload.check_wheels(tmp_path)


def test_desktop_rejects_reader_runtime_without_trust_roots(tmp_path, capfd):
    python = tmp_path / "python/bin/python3.12"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (tmp_path / "python/certifi.pem").touch()
    adapter = tmp_path / "src/velveteen/language_data.py"
    adapter.parent.mkdir(parents=True)
    (adapter.parent / "__init__.py").touch()
    # A bare client context validates hosts but has no trusted certificates.
    adapter.write_text("""
import ssl
MIRROR_HOST = "example.invalid"
class _PublicMirror:
    def __init__(self, host):
        self._context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
""")
    with pytest.raises(subprocess.CalledProcessError):
        payload.check_runtime(tmp_path)
    assert "Reader HTTPS requires hostname checks and trusted CA certificates" in capfd.readouterr().err
