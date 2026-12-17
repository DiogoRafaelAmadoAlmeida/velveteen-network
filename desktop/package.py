"""Package an offline payload and the pinned Electron runtime on their native host."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import plistlib
import shutil
import stat
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ELECTRON = HERE / "node_modules/electron/dist"
ICON = HERE / "assets/icon.png"
APP = json.loads((HERE / "app/package.json").read_text())
NAME, SLUG, VERSION = APP["productName"], APP["name"], APP["version"]
PREFIX = f"{NAME.replace(' ', '-')}-{VERSION}"
PACKAGE_VERSION = VERSION.replace("-", "~", 1)  # prereleases sort before 0.1.0
BUNDLE_ID = "org.velveteen.network"
COMMANDS = ("python/bin/python3.12", "bin/node", "bin/hc", "bin/holochain")
DEB_DEPENDS = (
    "libc6 (>= 2.34), libgcc-s1, libstdc++6, libgomp1, procps, libasound2t64 | libasound2, "
    "libatk-bridge2.0-0t64 | libatk-bridge2.0-0, libatk1.0-0t64 | libatk1.0-0, "
    "libatspi2.0-0t64 | libatspi2.0-0, libcairo2, libcups2t64 | libcups2, libdbus-1-3, "
    "libexpat1, libgbm1, libglib2.0-0t64 | libglib2.0-0, libgtk-3-0t64 | libgtk-3-0, "
    "libnspr4, libnss3, libpango-1.0-0, libudev1, libx11-6, libxcb1, libxcomposite1, "
    "libxdamage1, libxext6, libxfixes3, libxkbcommon0, libxrandr2"
)


def run(*args: str | Path) -> None:
    subprocess.run(args, check=True)


def resources(destination: Path, payload: Path) -> None:
    (destination / "default_app.asar").unlink(missing_ok=True)
    for source, folder in ((HERE / "app", "app"), (payload, "payload")):
        target = destination / folder
        shutil.copytree(source, target, symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
        # On macOS TMPDIR often begins /var, a symlink to /private/var.
        target = target.resolve(strict=True)
        for path in target.rglob("*"):
            if path.is_symlink() and (path.readlink().is_absolute()
                                      or not path.resolve(strict=True).is_relative_to(target)):
                raise ValueError(f"Non-portable link in {folder}: {path.relative_to(target)}")
    shutil.copyfile(ICON, destination / "app/icon.png")
    shutil.copyfile(HERE.parent / "LICENSE", destination / "LICENSE.velveteen")
    shutil.copyfile(ELECTRON / "LICENSE", destination / "LICENSE.electron")
    shutil.copyfile(ELECTRON / "LICENSES.chromium.html", destination / "LICENSES.chromium.html")


def linux(tmp: Path, payload: Path, output: Path) -> None:
    root = tmp / "stage"
    install = root / "opt" / SLUG
    shutil.copytree(ELECTRON, install, symlinks=True,
                    ignore=shutil.ignore_patterns("LICENSE", "LICENSES.chromium.html"))
    (install / "electron").rename(install / SLUG)
    resources(install / "resources", payload)
    for folder in ("bin", "share/applications", "share/pixmaps"):
        (root / "usr" / folder).mkdir(parents=True)
    (root / "usr/bin" / SLUG).symlink_to(f"../../opt/{SLUG}/{SLUG}")
    launcher = root / f"usr/share/applications/{SLUG}.desktop"
    shutil.copyfile(HERE / "packaging" / launcher.name, launcher)
    run("desktop-file-validate", launcher)
    shutil.copyfile(ICON, root / f"usr/share/pixmaps/{SLUG}.png")

    # A private build umask must not make root-owned runtimes unreadable.
    for path in root.rglob("*"):
        mode = path.lstat().st_mode
        if not stat.S_ISLNK(mode):
            path.chmod(0o755 if stat.S_ISDIR(mode) or mode & 0o111 else 0o644)
    (install / "chrome-sandbox").chmod(0o4755)
    size = sum((p.lstat().st_size + 1023) // 1024 for p in root.rglob("*"))
    control = root / "DEBIAN/control"
    control.parent.mkdir(mode=0o755)
    control.write_text(
        f"Package: {SLUG}\nVersion: {PACKAGE_VERSION}\nArchitecture: amd64\n"
        "Section: education\nPriority: optional\n"
        "Maintainer: Velveteen Network contributors <noreply@github.com>\n"
        "Homepage: https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network\n"
        f"Installed-Size: {size}\nDepends: {DEB_DEPENDS}\n"
        "Description: Local Velveteen chat and opt-in learning with optional Holochain exchange\n"
    )
    run("dpkg-deb", "--root-owner-group", "-Zzstd", "-z5", "--build", root,
        output / f"{PREFIX}-linux-amd64.deb")
    run("rpmbuild", "-bb", "--define", f"_topdir {tmp}", "--define",
        f"app_version {PACKAGE_VERSION}", HERE / f"packaging/{SLUG}.spec")
    rpm, = (tmp / "RPMS/x86_64").glob("*.rpm")
    shutil.move(rpm, output / f"{PREFIX}-linux-x86_64.rpm")


def mac_bundle(bundle: Path, identifier: str) -> None:
    info = bundle / "Contents/Info.plist"
    metadata = plistlib.loads(info.read_bytes())
    executables = bundle / "Contents/MacOS"
    # Electron helper plists can omit CFBundleExecutable and rely on the old bundle name.
    executable, = executables.iterdir()
    executable.rename(executables / bundle.stem)
    release = VERSION.split("-")[0]
    metadata.update(CFBundleName=bundle.stem, CFBundleDisplayName=bundle.stem,
                    CFBundleIdentifier=identifier, CFBundleExecutable=bundle.stem,
                    CFBundleShortVersionString=release, CFBundleVersion=release)
    if identifier == BUNDLE_ID:
        metadata.pop("ElectronAsarIntegrity", None)  # only covered the removed default_app.asar
        # The locked PyTorch and NumPy wheels target macOS 14 or newer.
        if int(metadata.get("LSMinimumSystemVersion", "0").split(".")[0]) < 14:
            metadata["LSMinimumSystemVersion"] = "14.0"
        metadata.update(CFBundleIconFile="velveteen.icns",
                        LSApplicationCategoryType="public.app-category.education")
    info.write_bytes(plistlib.dumps(metadata))


def mac_icon(tmp: Path, destination: Path) -> None:
    icons = tmp / "velveteen.iconset"
    icons.mkdir()
    for size in (16, 32, 128, 256, 512):
        for scale, suffix in ((1, ""), (2, "@2x")):
            run("sips", "-z", str(size * scale), str(size * scale), ICON, "--out",
                icons / f"icon_{size}x{size}{suffix}.png")
    run("iconutil", "-c", "icns", icons, "-o", destination)


def sign_mac(app: Path) -> None:
    # Sign nested code from the inside out. Python extension modules and dylibs
    # can lack an executable bit and are outside the standard Frameworks tree.
    run("xattr", "-cr", app)
    for directory, _, files in os.walk(app, topdown=False):
        folder = Path(directory)
        for filename in files:
            path = folder / filename
            if path.is_symlink():
                continue
            with path.open("rb") as binary:
                magic = binary.read(4)
            if magic in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
                run("codesign", "--force", "--timestamp=none", "--sign", "-", path)
        if folder.suffix in (".framework", ".app", ".xpc"):
            run("codesign", "--force", "--timestamp=none", "--sign", "-", folder)
    run("codesign", "--verify", "--deep", "--strict", "--verbose=2", app)


def macos(tmp: Path, payload: Path, output: Path) -> None:
    image = tmp / "image"
    app = image / f"{NAME}.app"
    shutil.copytree(ELECTRON / "Electron.app", app, symlinks=True)
    contents = app / "Contents"
    resources(contents / "Resources", payload)
    mac_bundle(app, BUNDLE_ID)
    for helper in (contents / "Frameworks").glob("Electron Helper*.app"):
        suffix = helper.stem.removeprefix("Electron Helper").strip(" ()").lower()
        renamed = helper.rename(helper.with_name(helper.name.replace("Electron", NAME, 1)))
        mac_bundle(renamed, BUNDLE_ID + ".helper" + (f".{suffix}" if suffix else ""))
    mac_icon(tmp, contents / "Resources/velveteen.icns")
    run("lipo", contents / "MacOS" / NAME, "-verify_arch", "arm64")
    for command in COMMANDS:
        run("lipo", contents / "Resources/payload" / command, "-verify_arch", "arm64")
    sign_mac(app)
    (image / "Applications").symlink_to("/Applications", target_is_directory=True)
    dmg = output / f"{PREFIX}-macos-arm64.dmg"
    run("hdiutil", "create", "-ov", "-volname", NAME, "-srcfolder", image,
        "-fs", "HFS+", "-format", "UDZO", dmg)
    run("hdiutil", "verify", dmg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build = {("linux", "x86_64"): linux, ("darwin", "arm64"): macos}.get(
        (sys.platform, platform.machine()))
    if build is None:
        parser.error("Use a native Linux x86_64 or macOS arm64 host")
    payload = args.payload.resolve(strict=True)
    if not (HERE / "app" / APP["main"]).is_file() or not (payload / "runtime.py").is_file():
        parser.error("Missing desktop entry point or payload/runtime.py")
    for command in COMMANDS:
        if not (payload / command).is_file() or not os.access(payload / command, os.X_OK):
            parser.error(f"Missing payload executable: {command}")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="velveteen-package-") as work:
        build(Path(work), payload, args.output.resolve())


if __name__ == "__main__":
    main()
