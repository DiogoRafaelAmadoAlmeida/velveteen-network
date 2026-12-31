"""Only successful main-branch packages from the requested commit can reach a release draft."""
from pathlib import Path
from unittest.mock import Mock
import zipfile

import pytest

from desktop import package, stage_release as release


REPO = "example/network"
SHA = "c" * 40
RUN = dict(head_sha=SHA, head_branch="main", event="workflow_dispatch", conclusion="success",
           path=".github/workflows/desktop-alpha.yml", head_repository={"full_name": REPO})


@pytest.mark.parametrize("change", [dict(head_sha="d" * 40), dict(head_branch="demo"),
                                    dict(path=".github/workflows/pages.yml"), dict(conclusion="cancelled"),
                                    dict(event="pull_request"), dict(head_repository={"full_name": "fork/network"})])
def test_untrusted_or_failed_build_is_rejected(change):
    release.verify_run(RUN, SHA, REPO)
    with pytest.raises(ValueError, match="origin"):
        release.verify_run(dict(RUN, **change), SHA, REPO)


def test_archive_is_pinned_before_unpacking_and_members_are_exact(tmp_path):
    names = release.files(package.VERSION)["desktop-Linux-X64"]
    archive = tmp_path / "input.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as writer:
        for name in names:
            writer.writestr(name, name)
    artifact = dict(size_in_bytes=archive.stat().st_size, digest="sha256:" + release.digest(archive))
    for override in (dict(size_in_bytes=1), dict(digest="sha256:" + SHA)):
        with pytest.raises(ValueError, match="mismatch"):
            release.unpack(archive, dict(artifact, **override), names)
    with pytest.raises(ValueError, match="set"):
        release.unpack(archive, artifact, names[:1])
    assert not (tmp_path / names[0]).exists()
    release.unpack(archive, artifact, names)
    assert all((tmp_path / name).read_text() == name for name in names)


def test_staging_rejects_bad_inputs_and_incomplete_matrix(tmp_path, monkeypatch):
    command = Mock()
    monkeypatch.setattr(release.subprocess, "run", command)
    for run, sha in (("x", SHA), ("1", "HEAD")):
        with pytest.raises(ValueError, match="reference"):
            release.stage(tmp_path, REPO, run, sha)
    command.assert_not_called()
    monkeypatch.setattr(release, "api", Mock(side_effect=[RUN, {"jobs": []}]))
    with pytest.raises(ValueError, match="incomplete"):
        release.stage(tmp_path, REPO, "1", SHA)
    assert all(call.args[0][0] == "git" for call in command.call_args_list)
    comparison = command.call_args_list[-1].args[0]
    assert {"desktop/app", "desktop/packaging", "desktop/package.py", "desktop/build_payload.py",
            "desktop/package.json", "desktop/package-lock.json", "holochain/client"} <= set(comparison)


def test_dispatch_is_manual_and_stops_at_an_unpublished_draft():
    root = Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/desktop-draft.yml").read_text()
    assert "workflow_dispatch:" in workflow and "push:" not in workflow and "pull_request" not in workflow
    assert "github.ref == 'refs/heads/main'" in workflow and "persist-credentials: false" in workflow
    assert "GH_TOKEN:" in workflow and "python3 -I desktop/stage_release.py" in workflow
    script = (root / "desktop/stage_release.py").read_text()
    assert '"--draft", "--prerelease"' in script and '"--target", sha' in script
    assert '"--clobber"' not in script


def test_draft_reports_sizes_and_checksums_of_exact_uploads(tmp_path, capsys):
    assets = [tmp_path / name for group in release.files(package.VERSION).values() for name in group]
    for asset in assets:
        asset.write_bytes(asset.name.encode())
    sums = release.write_checksums(tmp_path, assets)
    assert sums.name == "SHA256SUMS"
    assert sums.read_text().splitlines() == [f"{release.digest(a)}  {a.name}" for a in assets]
    log = capsys.readouterr().out.splitlines()
    for asset in [*assets, sums]:
        assert f"Asset bytes {asset.stat().st_size}  {asset.name}" in log
        assert f"{release.digest(asset)}  {asset.name}" in log
