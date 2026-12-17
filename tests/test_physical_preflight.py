from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts import physical_preflight as check
from test_continuous_education import lab


def test_preflight_is_read_only_scoped_and_redacts_conductor_output(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check.sys, "platform", "darwin")
    monkeypatch.setattr(check.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(check, "locked_dependencies", lambda system: system == "darwin")
    client = tmp_path / "holochain/client/node_modules/@holochain/client/package.json"
    client.parent.mkdir(parents=True)
    client.write_text('{"version":"0.21.0"}')
    calls = []
    def run(*args):
        calls.append(args)
        return {("hc", "--version"): "holochain_cli 0.7.2", ("node", "--version"): "v22.0.0",
                ("holochain", "--version"): "holochain 0.7.2",
                ("node", "holochain/client/check-apps.mjs", "31510"):
                    "unrelated-private-data enabled\ntraining-app enabled"}[args]
    monkeypatch.setattr(check, "command", run)
    target = tmp_path / "work/device-trial"
    bundle = tmp_path / "test.happ"
    bundle.write_bytes(b"fixture")
    flags = ["--destination", str(target), "--expect", "macos-arm64", "--min-disk-mib", "1",
             "--happ", str(bundle), "--sha256", sha256(b"fixture").hexdigest()]
    report = check.preflight(check.parse(flags))
    assert report["ready"] and not report["independent_device_verified"]
    assert not target.parent.exists() and len(calls) == 3
    args = check.parse([*flags, "--app-id", "training-app", "--admin-port", "31510"])
    report = check.preflight(args)
    assert report["ready"] and "unrelated-private-data" not in json.dumps(report)
    assert str(tmp_path) not in json.dumps(report)
    args.app_id = "wrong"
    assert not check.preflight(args)["ready"]
    bundle.write_bytes(b"changed")
    assert not check.preflight(check.parse(flags))["checks"]["pinned_happ"]
    monkeypatch.setattr(check.platform, "machine", lambda: "x86_64")
    assert not check.preflight(check.parse(flags))["checks"]["native_target"]


@pytest.mark.parametrize("version, supported", [("v20.19.0", False), ("v21.7.3", False), ("v22.0.0", True)])
def test_preflight_matches_locked_holochain_client_node_requirement(tmp_path, monkeypatch, version, supported):
    bridge = check.ROOT / "holochain/client"
    packages = json.loads((bridge / "package-lock.json").read_text())["packages"]
    required = packages["node_modules/@holochain/client"]["engines"]["node"]
    declared = json.loads((bridge / "package.json").read_text())["engines"]["node"]
    assert required == packages[""]["engines"]["node"] == declared == ">=22.0.0"
    monkeypatch.setattr(check, "ROOT", tmp_path)
    monkeypatch.setattr(check, "command", lambda *args: version if args == ("node", "--version") else "")
    report = check.preflight(check.parse(["--destination", str(tmp_path / "work/device-trial")]))
    assert report["checks"]["node_22_or_newer"] is supported


def test_preflight_rejects_reuse_escape_and_unpaired_options(tmp_path, monkeypatch):
    monkeypatch.setattr(check, "ROOT", tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    used = work / "used"
    used.mkdir()
    alias = work / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    assert check.safe_destination(work / "new")
    for path in (work, used, tmp_path / "other", work / "../other", alias / "new"):
        assert not check.safe_destination(path)
    for flags in (["--app-id", "test"], ["--admin-port", "1"],
                  ["--admin-port", "99999", "--app-id", "test"], ["--sha256", "0"*64],
                  ["--happ", "not-a-path"], ["--min-disk-mib", "-1"]):
        with pytest.raises(SystemExit):
            check.parse(["--destination", str(work / "new"), *flags])


def test_packaged_synchronization_bundle_is_pinned():
    assert check.verified_bundle(check.SYNC, check.SYNC_SHA)
    assert not check.verified_bundle(Path("not-a-bundle"), check.SYNC_SHA)


def test_verify_device_checks_full_local_lineage_and_weights(lab, tmp_path):
    from scripts.verify_device import verify
    from test_enrollment import transitioned
    from velveteen.authority import endorse, proposal
    from velveteen.enrollment import digest
    from velveteen.parallel_registry import ParallelRegistry
    from velveteen.parallel_reduction import RULES

    pin = digest(lab.policy.export())
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(lab.policy.export()))
    seed = verify(path, lab.registry.path, pin, 0)
    assert seed["generation"] == 0 and seed["weight_hash"] == lab.active["weight_hash"]
    assert str(tmp_path) not in json.dumps(seed)
    with pytest.raises(ValueError):
        verify(path, lab.registry.path, pin, 1)
    network, _ = transitioned(lab, tmp_path)
    charter = proposal(network, lab.active, [digest(i) for i in range(4)], rules=RULES)
    proofs = [endorse(network, lab.active, charter, k) for k in lab.keys[:2]]
    registry = ParallelRegistry(tmp_path / "committee.json", network, charter, proofs)
    registry.install(lab.seed, [])
    path.write_text(json.dumps(registry.export()))
    actual = verify(path, registry.path, pin, 0)
    assert actual["schema"] == 5 and actual["model_id"] == seed["model_id"]
    with pytest.raises(ValueError, match="unknown"):
        verify(path, registry.path, digest("fake"), 0)
    state = registry.read()
    state["active"]["weight_hash"] = digest("tampered")
    registry.path.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="checkpoint"):
        verify(path, registry.path, pin, 0)
