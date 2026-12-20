"""Build the native offline runtime from public, pinned inputs in a fresh directory.

Run with Python 3.12, Git and curl on Linux x86_64 or macOS arm64. The outer
desktop shell is packaged separately. Never copy a checkout's Python environment,
node_modules, prepared corpora, identities, sandbox or local model directories.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import distributions
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PILOT = "https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases/download/v0.1.0-pilot"
PILOT_SHA = "c6e488f2c32e03fc92a6e42acfdd793e737976d14f1da6f2cb73aeb957277877"
HAPP_SHA = "09d49f70a66ae6ce7bc0845693950b565d099b0398868374b75eb18ee1525d7c"
SYNC_HAPP_SHA = "18923af484a9383026045c89eae788a895cecaf845d492b732b35d9373050662"
SEED_ID = "sha256:4fa8211f7c4985468af30552d0fccaca1acaa5bde3e9871035fe82beac3d8da1"
TRAIN_ID = "sha256:9de286592372f3a0c50cd421a561a3530f7012dad7e2801e55473277e5b5fe2c"
EVAL_ID = "sha256:2ed4b37633393a5e4c9c64dc2717d0d8d56d889f0b3f7fd21819946f095184fc"
ASTRAL = "https://github.com/astral-sh/python-build-standalone"
PYTHON = "3.12.16"
BUILD = "20261026"
NODE = "v22.24.0"
HOLOCHAIN = "https://github.com/holochain/holochain/releases/download/holochain-0.7.2"
# Astral's SHA256SUMS, Node's SHASUMS256.txt and the original hApp installation guides.
TARGETS = {
    ("linux", "x86_64"): {
        "triple": "x86_64-unknown-linux-gnu", "node_platform": "linux-x64",
        "python": "ce4f6d0a6cfdb3bed6e44c2f9affd85943c76a42e25ad3a259002f31d6fb8a20",
        "node": "041b90ba23e6cdf953295aa9eb437e4eba1e161eb492d52b63c1860ae428a463",
        "hc": "52af35d1d68ebe40b15af8ae998b0a2dc50bd3bb488451b609d48587a68171bb",
        "holochain": "7db9c857fe06beae6eb81491bfbbd2f09aa1c8d540f86b8fe78d2bfc29acc3c2",
    },
    ("darwin", "arm64"): {
        "triple": "aarch64-apple-darwin", "node_platform": "darwin-arm64",
        "python": "353d5f1b4fd2715e7053f12f068435d5bbad16b91e057006b5d01e0925709a7e",
        "node": "3c50870c74752340f1413be9b5005f1b1d71dbbe8e1a890a9425568614a75b5b",
        "hc": "6d3505414eefae34e845a676ba0c662edf9dad13dc446f53148d61edebe8d33b",
        "holochain": "aa9399112826bf734875572b990d2f66e74eafe4118a0290936c753ed5a8be79",
    },
}


def verify(file: Path, digest: str) -> Path:
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {file.name}")
    return file


def download(tmp: Path, url: str, digest: str, cache: Path | None) -> Path:
    name = url.rsplit("/", 1)[1]
    if cache and (cache / name).is_file():
        return verify(cache / name, digest)
    file = tmp / name
    subprocess.run(["curl", "-q", "--proto", "=https", "-fsSL", "--retry", "3",
                    "--max-time", "300", "-o", file, url], check=True)
    return verify(file, digest)


def copy_source(relative: str, dest: Path):
    path = ROOT / relative
    if not path.is_relative_to(ROOT) or path.resolve() != path or not path.is_file():
        raise ValueError(f"expected regular source file: {relative}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, dest)


def application(stage: Path):
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", "src/velveteen/*.py"], cwd=ROOT)
    for name in tracked.decode().split("\0"):
        if name and Path(name).parent == Path("src/velveteen"):
            copy_source(name, stage / name)
    for name in ("lessons.json", "static/dashboard.css", "static/dashboard.js", "static/index.html",
                 "static/parallel.html", "static/parallel.css", "static/parallel.js"):
        copy_source("src/velveteen/" + name, stage / "src/velveteen" / name)
    copy_source("desktop/runtime.py", stage / "runtime.py")
    copy_source("LICENSE", stage / "licenses/Velveteen.txt")
    copy_source("data/examples/seed.provenance.json", stage / "licenses/seed.provenance.json")
    for bundle, digest in (("velveteen_network.happ", HAPP_SHA), ("velveteen_sync.happ", SYNC_HAPP_SHA)):
        happ = "holochain/happ/" + bundle
        copy_source(happ, stage / happ)
        verify(stage / happ, digest)
    for name in ("bridge.mjs", "endpoint.mjs", "serialization.mjs", "check-apps.mjs",
                 "package.json", "package-lock.json"):
        copy_source("holochain/client/" + name, stage / "holochain/client" / name)


def prepare_data(stage: Path, tmp: Path, cache: Path | None):
    sys.path.insert(0, str(stage / "src"))
    sys.dont_write_bytecode = True
    from velveteen.dataset import prepare_dataset, load_prepared_dataset
    from velveteen.language_data import download_source, prepare_approved_source

    archive = download(tmp, f"{PILOT}/velveteen-seed-checkpoint.tar.gz", PILOT_SHA, cache)
    with tarfile.open(archive) as bundle:
        bundle.extractall(tmp, filter="data")
    (tmp / "artifacts/seed-run").rename(stage / "seed-run")
    copy_source("data/examples/seed.txt", tmp / "seed.txt")
    train, evaluation = stage / "datasets/train", stage / "datasets/evaluation"
    prepare_dataset(tmp / "seed.txt", train, "Velveteen original seed fixture", "CC0-1.0")
    wizard = tmp / "wizard.txt"
    if cache and (cache / wizard.name).is_file():
        shutil.copyfile(cache / wizard.name, wizard)
    download_source("pg-wizard-55", wizard)
    prepare_approved_source(wizard, evaluation, "pg-wizard-55")
    for folder, expected in ((train, TRAIN_ID), (evaluation, EVAL_ID)):
        if load_prepared_dataset(folder).manifest["dataset_id"] != expected:
            raise ValueError(f"unexpected prepared dataset: {folder.name}")
    if any("gutenberg" in file.read_text(encoding="utf-8").lower() for file in evaluation.glob("*.txt")):
        raise ValueError("unremoved book notices")


def check_wheels(packages: Path):
    # Constraints only apply to named dependencies. Fail closed if a platform
    # wheel pulls in anything outside the reviewed lock.
    pins = {row.split(";")[0].strip().lower().replace("-", "_")
            for row in (ROOT / "requirements.lock").read_text().splitlines() if "==" in row}
    for wheel in distributions(path=[str(packages)]):
        pin = f"{wheel.name}=={wheel.version}".lower().replace("-", "_")
        if pin not in pins:
            raise ValueError(f"unlocked dependency: {pin}")


def python_runtime(stage: Path, tmp: Path, target: dict, cache: Path | None):
    url = f"{ASTRAL}/releases/download/{BUILD}/cpython-{PYTHON}%2B{BUILD}-{target['triple']}-install_only_stripped.tar.gz"
    with tarfile.open(download(tmp, url, target["python"], cache)) as bundle:
        members = (m for m in bundle if (m.name == "python/bin/python3.12" or m.name.startswith("python/lib/"))
                   and "__pycache__" not in m.name and not m.name.endswith(".pyc"))
        bundle.extractall(stage, members=members, filter="data")
    # Use this interpreter's own pip in isolation. Keep scripts with absolute
    # shebangs, pip, pytest and caches out of the shipped installation.
    python = stage / "python/bin/python3.12"
    packages = stage / "python/lib/python3.12/site-packages"
    # The standalone interpreter's compiled-in CA path varies by platform.
    # Retain the Mozilla trust bundle from this checksum-pinned archive.
    certifi = packages / "pip/_vendor/certifi"
    shutil.copyfile(certifi / "cacert.pem", stage / "python/certifi.pem")
    shutil.copyfile(certifi / "LICENSE", stage / "licenses/certifi.txt")
    deps = tmp / "wheels"
    subprocess.run([python, "-IBm", "pip", "--isolated", "--disable-pip-version-check", "install",
                    "--only-binary=:all:", "--no-compile", "--target", deps,
                    "-r", ROOT / "requirements.txt", "-c", ROOT / "requirements.lock"], check=True, cwd=tmp)
    packages.rename(tmp / "installer")
    packages.mkdir()
    for entry in deps.iterdir():
        if entry.name not in {"bin", "share"}:
            entry.rename(packages / entry.name)
    check_wheels(packages)
    source = download(tmp, f"{ASTRAL}/archive/refs/tags/{BUILD}.tar.gz",
                      "68de4af184e78f6338a91ddb48570da92cbdc24138ff44527d58a1e23a4e86e9", cache)
    with tarfile.open(source) as bundle:
        notices = (m for m in bundle if m.isfile() and m.name.startswith(f"python-build-standalone-{BUILD}/LICENSE"))
        bundle.extractall(stage / "licenses", members=notices, filter="data")


def peer_tools(stage: Path, tmp: Path, target: dict, cache: Path | None):
    prefix = f"node-{NODE}-{target['node_platform']}"
    url = f"https://nodejs.org/dist/{NODE}/{prefix}.tar.gz"
    with tarfile.open(download(tmp, url, target["node"], cache)) as bundle:
        members = (m for m in bundle if m.name in {f"{prefix}/bin/node", f"{prefix}/LICENSE"}
                   or m.name.startswith(f"{prefix}/lib/node_modules/npm/"))
        bundle.extractall(tmp, members=members, filter="data")
    (stage / "bin").mkdir()
    node = stage / "bin/node"
    (tmp / prefix / "bin/node").rename(node)
    (tmp / prefix / "LICENSE").rename(stage / "licenses/Node.txt")
    client = stage / "holochain/client"
    subprocess.run([node, tmp / prefix / "lib/node_modules/npm/bin/npm-cli.js", "ci",
                    "--ignore-scripts", "--omit=dev", "--no-audit", "--no-fund"], cwd=client, check=True)
    license_file = client / "node_modules/@holochain/client/LICENSE"
    verify(license_file, "ba9a0aa1ece7672d2bd75461b6a8aa767212cc08990d82de26125c7c5b5f69a6")
    shutil.copyfile(license_file, stage / "licenses/Holochain.md")
    for name in ("hc", "holochain"):
        source = download(tmp, f"{HOLOCHAIN}/{name}-{target['triple']}", target[name], cache)
        dest = stage / "bin" / name
        shutil.copyfile(source, dest)
        dest.chmod(0o755)
        subprocess.run([dest, "--version"], check=True, cwd=tmp)
    subprocess.run([node, "--input-type=module", "-e", "import '@holochain/client'"], check=True, cwd=client)


def check_runtime(stage: Path):
    # Load through the actual dashboard code, isolated from the builder and user site.
    probe = """
from pathlib import Path
import os, ssl, sys
sys.path.insert(0, str(Path('src').resolve()))
# Use the same CA file as the installed supervisor, independent of the builder.
os.environ["SSL_CERT_FILE"] = str(Path("python/certifi.pem").resolve(strict=True))
os.environ.pop("SSL_CERT_DIR", None)
from velveteen.language_data import MIRROR_HOST, _PublicMirror
context = _PublicMirror(MIRROR_HOST)._context
if (not context.check_hostname or context.verify_mode != ssl.CERT_REQUIRED
        or not context.cert_store_stats()["x509_ca"]):
    raise RuntimeError("Reader HTTPS requires hostname checks and trusted CA certificates")
import torch
torch.set_num_threads(1)
from velveteen.server import ModelRuntime
from velveteen.holochain_bridge import _bridge_script
_bridge_script()
print(ModelRuntime.load(Path('seed-run')).metadata['checkpoint_id'])
"""
    result = subprocess.check_output([stage / "python/bin/python3.12", "-IBc", probe], text=True, cwd=stage)
    if result.strip() != SEED_ID:
        raise ValueError("unexpected pilot checkpoint")


def build(output: Path, cache: Path | None = None):
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("output must be a new or empty directory")
    target = TARGETS.get((sys.platform, platform.machine()))
    if target is None or sys.version_info[:2] != (3, 12):
        raise ValueError("use Python 3.12 on Linux x86_64 or macOS arm64")
    output = output.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        tmp = Path(scratch)
        stage = tmp / "Velveteen payload"
        application(stage)
        prepare_data(stage, tmp, cache)
        python_runtime(stage, tmp, target, cache)
        peer_tools(stage, tmp, target, cache)
        copy_source("desktop/payload_notices.txt", stage / "licenses/README.txt")
        check_runtime(stage)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="optional read-only cache of pinned release files and wizard.txt")
    args = parser.parse_args()
    build(args.output, args.cache)
