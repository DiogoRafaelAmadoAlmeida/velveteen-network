"""Keep public installer links in sync with the packaged application."""
import json
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
APP = json.loads((ROOT / "desktop/app/package.json").read_text())
RELEASE = "https://github.com/DiogoRafaelAmadoAlmeida/velveteen-network/releases"
VERSION = APP["version"]
DOWNLOAD = f"{RELEASE}/download/v{VERSION}/"


@pytest.mark.parametrize("page, suffixes", [
    ("index", ["linux-amd64.deb", "linux-x86_64.rpm"]),
    ("macos", ["macos-arm64.dmg"]),
])
def test_desktop_links_and_consent(page, suffixes):
    raw = (ROOT / f"docs/{page}.html").read_text()
    hero = raw.split('id="desktop">', 1)[1].split("</section>", 1)[0]
    prefix = APP["productName"].replace(" ", "-") + "-" + VERSION
    assert f"v{VERSION} ·" in hero
    mission = hero.split('<div class="objective">', 1)[1].split("</div>", 1)[0]
    assert "model sharding" in mission and "stores and runs part of the same model" in mission
    assert "combined memory" in mission and "new layers" in mission
    assert '<a href="#distributed">model sharding</a>' in hero
    assert "model sharding" in raw.split('<meta name="description"', 1)[1].split(">", 1)[0]
    heading = "<h2>The main objective is decentralized, continuous machine learning.</h2>"
    assert hero.index('class="actions"') < hero.index(heading) < hero.index('class="notice"')
    assert ("Imagine a language model where thousands of ordinary computers contribute processing power "
            "towards developing a shared intelligence through Holochain, without depending on centralized "
            "AI infrastructure." in hero)
    files = [f"{DOWNLOAD}{prefix}-{suffix}" for suffix in suffixes]
    assert re.findall(r'<a [^>]*href="([^"]+)" download[ >]', hero) == files
    assert f'href="{DOWNLOAD}SHA256SUMS"' in hero
    assert f'href="{RELEASE}/tag/v{VERSION}"' in hero
    for url in files:
        assert url in (ROOT / "README.md").read_text()
    assert 'href="#join"' in hero and 'id="join"' in raw
    assert 'src="velveteen.png"' in hero and (ROOT / "docs/velveteen.png").is_file()
    assert 'href="onboarding.css"' in raw and (ROOT / "docs/onboarding.css").is_file()
    assert "Chat offline" in hero and "Each launch starts with training and peer sharing off" in hero
    assert hero.index("consent box") < hero.index("Train Velveteen now")
    assert "Stop training now" in hero and "close the app" in hero
    assert "Project Gutenberg mirror over HTTPS" in hero
    assert "IP address" in hero and "which books you request and when" in hero
    assert "chats stay private and out of training" in hero
    assert "INTERNET_EDUCATION.md" in hero and "new English books" in hero
    assert "machine-readable catalog" in hero and "daily while training" in hero
    assert "metadata" in hero and "U.S. public domain" in hero and "local rights" in hero
    assert "bias" in hero and "skips duplicates" in hero and "SHA-256" in hero
    assert "passages from one book" in hero and "only part" in hero
    assert "2 GiB" in hero and "4 or 8 GiB" in hero and "Saved models are kept" in hero
    assert "rotates through" not in hero
    assert "verified cached copies" in hero and "retries" in hero and "never falls back to the CC0 sample" in hero
    assert "Connect to Holochain" in hero and "earlier offline learning" in hero and "Disconnect Holochain" in hero
    assert "Upgrading?" in hero and "Keep your workspace" in hero
    if page == "macos":
        assert 'aria-describedby="gatekeeper"' in hero and 'id="gatekeeper"' in hero
        assert "macOS 14+" in hero and "Apple Silicon" in hero
        assert "ad-hoc signed" in hero and "no Apple notarization" in hero
        assert "Gatekeeper" in hero and "https://support.apple.com/en-us/102445" in hero
    else:
        assert "glibc 2.34" in hero and "x86_64" in hero


def test_desktop_readmes_link_current_release_and_describe_reader_privacy():
    for path in ("README.md", "desktop/README.md"):
        guide = (ROOT / path).read_text().split("## About the project", 1)[0]
        assert f"{RELEASE}/tag/v{VERSION}" in guide
        assert "INTERNET_EDUCATION.md" in guide
        assert "IP address" in guide and "request times" in guide
        assert "new English books" in guide and "catalog daily while training" in guide
        assert "U.S. public domain" in guide and "local rights" in guide and "bias" in guide
        assert "one book per round" in guide and "verified cached books" in guide
        assert "Stop training now" in guide and "close the app" in guide
        assert "Disconnect Holochain" in guide and "Work offline" not in guide
        assert "Upgrading" in guide and "workspace" in guide
    assert f"{DOWNLOAD}SHA256SUMS" in (ROOT / "README.md").read_text()


def test_desktop_and_browser_guides_distinguish_discovery_from_the_original_readers():
    for path in ("README.md", "desktop/README.md"):
        guide = (ROOT / path).read_text()
        paragraph, = [p for p in guide.split("\n\n") if "--discover-books" in p]
        assert "`--internet-education --discover-books`" in paragraph and "`--evolution-dir`" in paragraph
        assert "`--internet-education` alone" in paragraph and "original three books" in paragraph


@pytest.mark.parametrize("path", ["README.md", "desktop/README.md", "docs/index.html", "docs/macos.html"])
def test_expert_guides_distinguish_connected_replication_from_training_consent(path):
    guide = (ROOT / path).read_text()
    intro = guide.split('id="join">', 1)[0].split("## About the project", 1)[0]
    assert "Mixture of Experts" in intro and "EXPERTS.md" in intro
    assert "complete decoder" in intro and "Chat runs entirely on your computer" in intro
    assert "up to eight" in intro and "up to two per token" in intro
    assert "improvement on separate text" in intro
    assert "automatically stores and serves verified expert files, even when training is off" in intro
    assert "publish your new experts and model updates only if you consent to train while connected" in intro
    assert "keep copies available" in intro and "Faster learning and better replies are not guaranteed" in intro
    assert guide.count("--experts") >= 2 and "velveteen peer run --open-network --evolution" in guide
    assert "--internet-education --discover-books" in guide and "--evolution-dir" in guide


def test_distributed_model_guides_explain_roles_growth_and_privacy_consistently():
    sections = []
    for name in ("index", "macos"):
        page = (ROOT / f"docs/{name}.html").read_text()
        hero, rest = page.split('<section id="distributed">')
        section = rest.split("</section>", 1)[0]
        sections.append(section)
        assert 'href="#distributed"' in hero and "Local by default" in hero
        assert "In local mode and when sharing updates, chats stay private" in hero
        assert "Distributed model" in section and "separate identity and workspace" in section
        assert "All communication between participants goes through Holochain" in section
        assert "signed public profile" in section and "even when your own training is off" in section
        assert "Return to local mode" in section and "copies on other computers can remain" in section
        assert "Start a model" in section and "packaged checkpoint" in section
        assert "session ID" in section and "Join session" in section and "chat with the same model" in section
        assert "Only the starter" in section and "Train Velveteen" in section and "discover books" in section
        assert "starter receives those numbers" in section and "intermediate values and gradients" in section
        assert "memory, storage and CPU time" in section and "reachable copy of each layer" in section
        assert "previous peak" in section and "one trainable layer per additional computer" in section
        assert "enough capacity" in section and "initially preserves the model’s predictions" in section
    assert sections[0] == sections[1]


@pytest.mark.parametrize("name", ["README.md", "desktop/README.md"])
def test_distributed_model_readmes_separate_local_and_remote_chat(name):
    guide = (ROOT / name).read_text()
    assert "MODEL_PARALLEL.md" in guide and "Distributed model" in guide
    assert "Start a model" in guide and "Join session" in guide and "session ID" in guide
    assert "starter receives" in guide and "intermediate values and gradients" in guide
    assert "previous peak" in guide and "one trainable layer" in guide and "preserve predictions" in guide
    assert "Return to local mode" in guide and "your own training is off" in guide
