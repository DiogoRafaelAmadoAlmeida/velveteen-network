"""Check installer layouts with disposable files, without signing or installing anything."""
import json
from pathlib import Path
import plistlib
import stat

import pytest

from desktop import package


def test_desktop_version_matches_build_and_locked_dependency_manifest():
    manifest = json.loads((package.HERE / "package.json").read_text())
    lock = json.loads((package.HERE / "package-lock.json").read_text())
    assert manifest["version"] == lock["version"] == lock["packages"][""]["version"] == package.VERSION
    assert package.PACKAGE_VERSION == package.VERSION.replace("-alpha", "~alpha")
    dashboard = (package.HERE.parent / "src/velveteen/static/parallel.html").read_text()
    assert f'<span id="version">v{package.VERSION}</span>' in dashboard


@pytest.fixture
def distribution(tmp_path, monkeypatch):
    electron = tmp_path / "electron"
    electron.mkdir()
    for name in ("LICENSE", "LICENSES.chromium.html"):
        (electron / name).write_text(name)
    monkeypatch.setattr(package, "ELECTRON", electron)
    payload = tmp_path / "offline payload"
    payload.mkdir()
    (payload / "runtime.py").touch()
    for command in package.COMMANDS:
        path = payload / command
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"\xcf\xfa\xed\xfe")
        path.chmod(0o700)
    (payload / "python/bin/python").symlink_to("python3.12")
    (payload / "__pycache__").mkdir()
    (payload / "__pycache__/private.pyc").touch()
    return electron, payload


@pytest.mark.parametrize("absolute", (True, False))
def test_no_external_payload_links(distribution, tmp_path, absolute):
    _, payload = distribution
    resources = tmp_path / "Resources"
    resources.mkdir()
    outside = resources / "outside"
    outside.write_bytes(b"private")
    (payload / "wrong").symlink_to(outside if absolute else "../outside")
    with pytest.raises(ValueError, match="Non-portable link"):
        package.resources(resources, payload)
    assert outside.read_bytes() == b"private"


def test_linux_launcher_permissions_and_payload(distribution, tmp_path, monkeypatch):
    electron, payload = distribution
    (electron / "resources").mkdir()
    (electron / "resources/default_app.asar").touch()
    for exe in ("electron", "chrome-sandbox"):
        (electron / exe).touch(mode=0o700)
    calls = []

    def record(*args):
        calls.append(args)
        if args[0] == "rpmbuild":
            result = tmp_path / "RPMS/x86_64/test.rpm"
            result.parent.mkdir(parents=True)
            result.touch()

    monkeypatch.setattr(package, "run", record)
    package.linux(tmp_path, payload, tmp_path)
    root = tmp_path / "stage"
    app = root / "opt/velveteen-network"
    launcher = root / "usr/bin/velveteen-network"
    assert launcher.resolve(strict=True) == app / "velveteen-network"
    assert stat.S_IMODE((app / "chrome-sandbox").stat().st_mode) == 0o4755
    assert stat.S_IMODE((app / "resources/payload/bin/hc").stat().st_mode) == 0o755
    assert stat.S_IMODE((electron / "chrome-sandbox").stat().st_mode) == 0o700
    assert "Exec=/usr/bin/velveteen-network\n" in (root / "usr/share/applications/velveteen-network.desktop").read_text()
    control = (root / "DEBIAN/control").read_text()
    assert "Architecture: amd64" in control and "libc6 (>= 2.34)" in control
    assert f"Version: {package.PACKAGE_VERSION}\n" in control
    assert f"app_version {package.PACKAGE_VERSION}" in next(call for call in calls if call[0] == "rpmbuild")
    assert (tmp_path / f"{package.PREFIX}-linux-x86_64.rpm").is_file()
    spec = (package.HERE / "packaging/velveteen-network.spec").read_text()
    assert "glibc >= 2.34" in spec
    assert "--root-owner-group" in next(call for call in calls if call[0] == "dpkg-deb")
    assert not (app / "resources/default_app.asar").exists()
    assert not (app / "resources/payload/__pycache__").exists()
    assert (app / "resources/app/icon.png").read_bytes() == package.ICON.read_bytes()
    assert (app / "resources/LICENSE.electron").read_text() == "LICENSE"


@pytest.mark.parametrize("minimum,expected", [("13.0", "14.0"), ("15.1", "15.1")])
def test_apple_helpers_and_inside_out_signing(distribution, tmp_path, monkeypatch, minimum, expected):
    electron, payload = distribution
    main = electron / "Electron.app"
    (main / "Contents/Resources").mkdir(parents=True)
    helper = main / "Contents/Frameworks/Electron Helper (Renderer).app"
    for bundle in (main, helper):
        (bundle / "Contents/MacOS").mkdir(parents=True)
        (bundle / "Contents/MacOS" / bundle.stem).write_bytes(b"\xcf\xfa\xed\xfe")
        # Electron's helper plist omits CFBundleExecutable.
        info = {"CFBundleName": bundle.stem}
        if bundle == main:
            info.update(LSMinimumSystemVersion=minimum, ElectronAsarIntegrity={"default_app.asar": {}})
        (bundle / "Contents/Info.plist").write_bytes(plistlib.dumps(info))
    (payload / "python/extension.so").write_bytes(b"\xcf\xfa\xed\xfe")
    # The system temporary directory can live behind a symlink on macOS.
    work = tmp_path / "var"
    work.symlink_to(tmp_path, target_is_directory=True)
    calls = []
    monkeypatch.setattr(package, "run", lambda *args: calls.append(args))
    package.macos(work, payload, tmp_path)
    app = work / "image/Velveteen Network.app"
    helper = app / "Contents/Frameworks/Velveteen Network Helper (Renderer).app"
    assert (work / "image/Applications").readlink() == Path("/Applications")
    for bundle in (app, helper):
        info = plistlib.loads((bundle / "Contents/Info.plist").read_bytes())
        assert info["CFBundleExecutable"] == info["CFBundleName"] == bundle.stem
        assert info["CFBundleVersion"] == info["CFBundleShortVersionString"] == package.VERSION.removesuffix("-alpha")
        assert (bundle / "Contents/MacOS" / bundle.stem).is_file()
        assert "ElectronAsarIntegrity" not in info
        if bundle == app:
            assert info["LSMinimumSystemVersion"] == expected
    signed = [args[-1] for args in calls if args[:2] == ("codesign", "--force")]
    assert signed[-1] == app and helper in signed
    assert app / "Contents/Resources/payload/python/extension.so" in signed
    assert any(args[:4] == ("codesign", "--verify", "--deep", "--strict") for args in calls)
    assert calls[-1][:2] == ("hdiutil", "verify")
