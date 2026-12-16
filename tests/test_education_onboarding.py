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
                            package["dependencies"]["@holochain/client"], "Node.js 20+", "#education"):
            assert requirement in page
        sections.append(page.split('<section id="education">',1)[1].split("</section>",1)[0])
        for command in re.findall(r"<pre>(.*?)</pre>", page, re.S):
            subprocess.run(["bash","-n"], input=unescape(command), text=True, check=True)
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
