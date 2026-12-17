"""Prevent the two platform guides and real command parsers from drifting apart."""
from hashlib import sha256
from html import unescape
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess

from velveteen.cli import _parser


ROOT = Path(__file__).resolve().parents[1]


def test_installation_requirements_and_educational_guide():
    sections = []
    package = json.loads((ROOT/"holochain/client/package.json").read_text())
    lock = (ROOT/"requirements.lock").read_text()
    for name in ("index", "macos"):
        page = (ROOT/f"docs/{name}.html").read_text()
        platform, machine = ("linux", "x86_64") if name == "index" else ("darwin", "arm64")
        wheel = next(line.split(";")[0] for line in lock.splitlines()
                     if line.startswith("torch==") and f'sys_platform == "{platform}"' in line)
        assert f"<code>{wheel}</code>" in page
        assert f"<code>{machine}</code>" in page and "uname -m" in page
        assert "torch.__version__" in page and "npm --version" in page
        ids = re.findall(r' id="([^"]+)"', page)
        assert len(set(ids)) == len(ids)
        assert set(re.findall(r'href="#([^"]+)"', page)) <= set(ids)
        for requirement in ("python3.12 -m venv", "pip install -r requirements.lock", "pip check",
                            "npm ci --prefix holochain/client", "Holochain 0.7.2", "node holochain/client/check-apps.mjs",
                            package["dependencies"]["@holochain/client"], "Node.js 22+", "#education"):
            assert requirement in page
        sections.append(page.split('<section id="education">',1)[1].split("</section>",1)[0])
        for command in re.findall(r"<pre>(.*?)</pre>", page, re.S):
            for shell in ("bash", "zsh"):
                if shutil.which(shell):
                    subprocess.run([shell, "-n"], input=unescape(command), text=True, check=True)
    assert sections[0] == sections[1]
    assert 'sys_platform == "linux"' in lock and 'sys_platform == "darwin"' in lock
    manual = (ROOT/"CONTINUOUS_EDUCATION.md").read_text()
    assert sha256((ROOT/"holochain/happ/velveteen_sync.happ").read_bytes()).hexdigest() in manual
    commands = []
    for block in re.findall(r"```sh\n(.*?)```", manual, re.S):
        for shell in ("bash", "zsh"):
            if shutil.which(shell):
                subprocess.run([shell, "-n"], input=block, text=True, check=True)
        for line in block.replace("\\\n", " ").splitlines():
            if line.startswith("velveteen "):
                args = shlex.split(line.split(" > ")[0])[1:]
                commands.append(_parser().parse_args(args))
    assert any(getattr(c, "education_cache", None) for c in commands)
    assert any(c.command == "serve" and c.port == 8020 and c.identity and c.active_registry for c in commands)


def test_pilot_installation_and_restart_follow_one_local_lineage():
    parser = _parser()
    workflow = (ROOT / ".github/workflows/native-platform-peer-exchange.yml").read_text()
    happ = "holochain/happ/velveteen_network.happ"
    commands = []
    for guide, target, check in (("index", "x86_64-unknown-linux-gnu", "sha256sum -c -"),
                                 ("macos", "aarch64-apple-darwin", "shasum -a 256 -c -")):
        page = (ROOT / f"docs/{guide}.html").read_text()
        pilot = page.split('<section id="education">')[0]
        blocks = [unescape(b).replace("\\\n", " ") for b in re.findall(r"<pre>(.*?)</pre>", pilot, re.S)]
        shell = "\n".join(blocks)
        assert shell.index("seed.tar.gz' | " + check) < shell.index("tar -xzkf artifacts/seed.tar.gz")
        assert f"{sha256((ROOT / happ).read_bytes()).hexdigest()}  {happ}' | {check}" in shell
        assert "https://github.com/holochain/holochain/releases/download/holochain-0.7.2" in shell
        for binary in ("hc", "holochain"):
            asset = f"{binary}-{target}"
            expected = re.search(rf"{binary}_asset={asset}\s+{binary}_sha256=([0-9a-f]{{64}})", workflow)
            assert expected and f"$release/{asset}" in shell
            assert f"{expected[1]}  {binary}' | {check}" in shell
        assert "hc sandbox --force-admin-ports=8888 run --all" in shell
        restart = pilot.split('<section id="restart">')[1]
        assert restart.index("Conductor launched") < restart.index("check-apps.mjs 8888") < restart.index("--replace")
        assert "identity create" not in restart and "peer join" not in restart
        generate, = [shlex.split(line) for line in shell.splitlines() if " generate " in line]
        assert generate[:8] == ["hc", "sandbox", "--force-admin-ports=8888", "generate",
                                "--app-id", "velveteen_network", "--network-seed", "velveteen-network-v1"]
        assert "--run=8889" in generate and f"$PWD/{happ}" in generate
        assert generate[generate.index("--root") + 1] == "$PWD/artifacts/peer-node/conductors"
        lines = [shlex.split(line)[1:] for line in shell.splitlines()
                 if line.strip().startswith("velveteen ") and "--help" not in line]
        commands.append(lines)
        inspect, key, train, download, holdout, local, token, join, online, peer, renewal = (
            parser.parse_args(line) for line in lines)
        assert inspect.command == "inspect" and inspect.run == local.run == online.run == peer.base_run
        assert key.identity_command == "create" and key.output == local.identity == online.identity == peer.identity
        assert train.command == "prepare-dataset" and (ROOT / train.input).is_file()
        assert train.output == local.contribute_dataset == online.contribute_dataset
        assert download.dataset_action == "download" and holdout.dataset_action == "prepare"
        assert download.source_id == holdout.source_id == "pg-wizard-55" and download.output == holdout.input
        assert holdout.output != train.output and [holdout.output] == local.evaluation_dataset == online.evaluation_dataset
        lab = page.split('<section id="language-lab">')[1]
        assert str(holdout.output) not in lab
        lab_data = re.search(r"--heldout-dataset (\S+)", lab)[1]
        assert f"--output {lab_data}</pre>" in lab
        assert local.evolution_dir and local.evolution_dir == online.evolution_dir
        assert not any((local.admin_url, local.app_url, local.app_token_file))
        assert peer.open_network and peer.evolution and peer.shared_dir == online.shared_dir
        assert peer.network_status_file == online.network_status_file
        assert not token.replace and renewal.replace and token.app_id == renewal.app_id == "velveteen_network"
        assert join.peer_command == "join" and join.identity == key.output
        assert (join.admin_url, join.app_url, join.app_token_file) == (peer.admin_url, peer.app_url, peer.app_token_file)
        assert peer.app_token_file == online.app_token_file == token.output == renewal.output
        assert token.admin_url == renewal.admin_url == online.admin_url == peer.admin_url == "ws://127.0.0.1:8888"
        assert token.app_port == renewal.app_port == 8889
        assert online.app_url == peer.app_url == "ws://127.0.0.1:8889"
    assert commands[0] == commands[1]


def test_permanent_holochain_boundary_and_enrollment_examples():
    from scripts.enroll import parser

    boundaries = [(ROOT/name).read_text().split("## Permanent Holochain communication boundary\n", 1)[1]
                  .split("\n## ", 1)[0].strip() for name in ("AGENTS.md", "ARCHITECTURE.md")]
    assert boundaries[0] == boundaries[1]
    for term in ("Holochain", "exclusive", "loopback", "explicit approval", "governance", "enrollment",
                 "membership", "peer discovery", "committees", "hierarchical aggregation", "checkpoint",
                 "educational material", "HTTPS", "bootstrap", "relays", "local conductor"):
        assert term in boundaries[0]
    guide = (ROOT/"DYNAMIC_ENROLLMENT.md").read_text()
    seen = set()
    for block in re.findall(r"```sh\n(.*?)```", guide, re.S):
        subprocess.run(["bash", "-n"], input=block, text=True, check=True)
        for line in block.splitlines():
            if line.strip().startswith("python scripts/enroll.py "):
                example = re.sub(r'\$\{G:\?\}|\$shard', '0', line.split(" > ")[0])
                seen.add(parser().parse_args(shlex.split(example)[2:]).command)
    assert seen == {"pin", "propose", "inspect", "endorse", "discover", "stage",
                    "request", "pending", "grant", "revoke", "verify"}
