"""Stage only the original, successful main-branch desktop packages. Never publish here."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import zipfile


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def output(*args):
    return subprocess.check_output(args, text=True).rstrip("\n")


def api(repo, path):
    return json.loads(output("gh", "api", f"repos/{repo}/{path}"))


def files(version):
    require(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+-alpha", version), "invalid desktop version")
    prefix = f"Velveteen-Network-{version}-"
    return {"desktop-Linux-X64": [prefix + "linux-amd64.deb", prefix + "linux-x86_64.rpm"],
            "desktop-macOS-ARM64": [prefix + "macos-arm64.dmg"]}


def verify_run(run, sha, repo):
    require(run["head_sha"] == sha and run["head_branch"] == "main" and run["event"] == "workflow_dispatch"
            and run["path"] == ".github/workflows/desktop-alpha.yml" and run["conclusion"] == "success"
            and run["head_repository"]["full_name"] == repo, "unexpected build origin or result")


def unpack(path, artifact, names):
    require(path.stat().st_size == artifact["size_in_bytes"] and "sha256:" + digest(path) == artifact["digest"],
            "artifact length or hash mismatch")
    with zipfile.ZipFile(path) as archive:
        require(sorted(archive.namelist()) == sorted(names), "unexpected installer set")
        for name in names:
            info = archive.getinfo(name)
            require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) and 0 < info.file_size < 2**31,
                    "unexpected package size or compression")
            with archive.open(info) as source, (path.parent / name).open("xb") as dest:
                shutil.copyfileobj(source, dest)


def verify_linux(deb, rpm):
    """Read package metadata and bytes without installing or launching anything."""
    subprocess.run(["rpm", "-K", rpm], check=True)
    records = output("rpm", "-qp", "--queryformat",
                     "[%{FILENAMES}\\t%{FILEMODES:octal}\\t%{FILEDIGESTS}\\t%{FILELINKTOS}\\n]", rpm)
    expected = {}
    for line in records.splitlines():
        name, mode, checksum, link = line.split("\t")
        if checksum or link:
            require(name not in expected, "duplicate RPM file")
            expected[name] = (int(mode, 8) & 0o7777, checksum, link)
    require({k for k, (mode, _, _) in expected.items() if mode & 0o6000} ==
            {"/opt/velveteen-network/chrome-sandbox"}, "unexpected privileged file")
    seen = set()
    with subprocess.Popen(["dpkg-deb", "--fsys-tarfile", deb], stdout=subprocess.PIPE) as process:
        with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
            for member in archive:
                require(member.uid == member.gid == 0, "unexpected file owner")
                if member.isdir():
                    continue
                name = member.name.removeprefix(".")
                require((member.isfile() or member.issym()) and name not in seen, "unexpected DEB member")
                checksum = hashlib.file_digest(archive.extractfile(member), "sha256").hexdigest() if member.isfile() else ""
                require(expected.get(name) == (stat.S_IMODE(member.mode), checksum, member.linkname),
                        f"DEB and RPM differ at {name}")
                seen.add(name)
        require(process.wait() == 0, "could not read DEB archive")
    require(seen == expected.keys(), "different file lists")
    require(not any("/evolution/readers/" in path or path.endswith(
        ("books.sqlite3", ".token", ".ed25519", "conductor.pass")) for path in seen), "private runtime material")
    base = "/opt/velveteen-network/resources/"
    sources = {"payload/" + f: Path(f) for f in output("git", "ls-files", "src/velveteen").splitlines()}
    sources.update({"app/" + f.name: f for f in Path("desktop/app").iterdir() if f.is_file()})
    sources["app/icon.png"] = Path("desktop/assets/icon.png")
    sources["payload/runtime.py"] = Path("desktop/runtime.py")
    for name in ("bridge.mjs", "endpoint.mjs", "serialization.mjs", "check-apps.mjs",
                 "package.json", "package-lock.json"):
        sources["payload/holochain/client/" + name] = Path("holochain/client", name)
    for happ in ("velveteen_sync.happ", "velveteen_network.happ"):
        sources["payload/holochain/happ/" + happ] = Path("holochain/happ", happ)
    for target, source in sources.items():
        require(expected[base + target][1] == digest(source), f"source mismatch for {source}")
    print(f"Matched {len(seen)} Linux files and links, including {len(sources)} project files.", flush=True)


def write_checksums(work, assets):
    sums = work / "SHA256SUMS"
    sums.write_text("".join(f"{digest(asset)}  {asset.name}\n" for asset in assets))
    print(sums.read_text(), flush=True)
    # Compare the uploaded draft with the exact native packages before publication.
    for asset in [*assets, sums]:
        print(f"Asset bytes {asset.stat().st_size}  {asset.name}", flush=True)
    print(f"{digest(sums)}  {sums.name}", flush=True)
    return sums


def stage(work, repo, run_id, sha):
    require(re.fullmatch(r"[0-9]+", run_id) and re.fullmatch(r"[0-9a-f]{40}", sha), "invalid build reference")
    subprocess.run(["git", "merge-base", "--is-ancestor", sha, "HEAD"], check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", sha, "HEAD", "--", "desktop/app",
                    "desktop/runtime.py", "desktop/assets", "desktop/build_payload.py", "desktop/package.py",
                    "desktop/package.json", "desktop/package-lock.json", "desktop/packaging",
                    "src/velveteen", "holochain/happ", "holochain/client",
                    ".github/workflows/desktop-alpha.yml"], check=True)
    path = f"actions/runs/{run_id}"
    verify_run(api(repo, path), sha, repo)
    jobs = api(repo, path + "/jobs")["jobs"]
    require(len(jobs) == 2 and {job["name"] for job in jobs} == {"packages (ubuntu-24.04)", "packages (macos-15)"}
            and all(job["conclusion"] == "success" for job in jobs), "native tests incomplete")
    version = json.loads(Path("desktop/app/package.json").read_bytes())["version"]
    variants = files(version)
    notes = Path("desktop/releases", version + ".md")
    require(f"v{version}" in notes.read_text() and f"actions/runs/{run_id}" in notes.read_text(),
            "release notes must identify this build")
    result = api(repo, path + "/artifacts")
    require(result["total_count"] == 2 and {a["name"] for a in result["artifacts"]} == variants.keys(),
            "unexpected release artifacts")
    for artifact in result["artifacts"]:
        require(not artifact["expired"] and artifact["workflow_run"]["head_sha"] == sha,
                "unexpected artifact commit or expiry")
        archive = work / (artifact["name"] + ".zip")
        with archive.open("xb") as stream:
            subprocess.run(["gh", "api", f"repos/{repo}/actions/artifacts/{artifact['id']}/zip"],
                           stdout=stream, check=True)
        unpack(archive, artifact, variants[artifact["name"]])
        print(artifact["name"], artifact["digest"], flush=True)
    assets = [work / name for names in variants.values() for name in names]
    verify_linux(*assets[:2])
    sums = write_checksums(work, assets)
    subprocess.run(["gh", "release", "create", "v" + version, "--repo", repo, "--draft", "--prerelease",
                    "--target", sha, "--title", f"Velveteen Network v{version}", "--notes-file", notes,
                    *assets, sums], check=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        stage(Path(directory), os.environ["GITHUB_REPOSITORY"], os.environ["BUILD_RUN"], os.environ["BUILD_SHA"])
