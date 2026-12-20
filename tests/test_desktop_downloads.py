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
    lead = hero.split('<p class="lead">', 1)[1].split("</p>", 1)[0]
    assert lead == (
        "Velveteen Network is a decentralised AI platform that enables collaborative training and inference "
        'through Holochain. Using <a href="#distributed">model sharding</a>, participating computers combine '
        "their computational power and memory to train, run and progressively expand a shared language model."
    )
    assert "model sharding" in raw.split('<meta name="description"', 1)[1].split(">", 1)[0]
    heading = "<h2>A decentralized, continuous machine learning.</h2>"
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
    assert hero.index("Online chat") < hero.index("Private local chat")
    assert "Each launch starts with training and peer sharing off" in hero
    assert "Use public text only" in hero and "review what you’ll share" in hero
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
        assert "new English books" in guide and "catalog" in guide and "daily" in guide
        assert "U.S. public domain" in guide and "local rights" in guide and "bias" in guide
        assert "one book" in guide and "verified cached books" in guide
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
def test_source_guides_preserve_optional_installation_flags(path):
    guide = (ROOT / path).read_text()
    assert guide.count("--experts") >= 2 and "velveteen peer run --open-network --evolution" in guide
    assert "--internet-education --discover-books" in guide and "--evolution-dir" in guide


def test_distributed_model_guides_explain_automatic_sharing_growth_and_privacy():
    sections = []
    for name in ("index", "macos"):
        page = (ROOT / f"docs/{name}.html").read_text()
        hero, rest = page.split('<section id="distributed">')
        section = rest.split("</section>", 1)[0]
        sections.append(section)
        assert "Mixture of Experts" not in hero and "EXPERTS.md" in hero
        assert "automatically stores and shares copies" in hero and "even when training is off" in hero
        assert "only if you consent to train while connected" in hero
        assert "In local mode and when sharing updates, chats stay private" in hero
        assert "Online chat · Distributed model" in section and "Open online chat" in section
        assert "separate identity and workspace" in section and "previous distributed workspace" in section
        assert "All communication between participants goes through Holochain" in section
        assert "signed public profile" in section and "automatically finds other computers" in section
        assert "Return to local mode" in section and "copies on other computers can remain" in section
        assert "Use public text only" in section and "intermediate values and gradients" in section
        assert "Before each reply" in section and "signed updates" in section and "fixed set of test passages" in section
        assert "lowest verified loss" in section and "never blends competing versions" in section
        assert "Local fallback" in section and "packaged checkpoint" in section
        assert "Any participant" in section and "Only then does this computer download books" in section
        assert "Stop training" in section and "still compute for others" in section
        assert "last reader" in section and "new online lessons pause" in section
        assert "memory, storage and CPU time" in section and "reachable copy of every layer" in section
        assert "Unique weights" in section and "Replicas" in section and "disk backups" in section
        assert "previous peak" in section and "one trainable layer per additional computer" in section
        assert "enough capacity" in section and "initially preserves the model’s predictions" in section
        assert not re.search(r"\b(starter|host|session)\b", section, re.IGNORECASE)
    assert sections[0] == sections[1]


@pytest.mark.parametrize("name", ["README.md", "desktop/README.md"])
def test_distributed_model_readmes_separate_local_and_remote_chat(name):
    guide = (ROOT / name).read_text()
    assert "MODEL_PARALLEL.md" in guide and "Distributed model" in guide
    assert "Online chat" in guide and "Private local chat" in guide and "fallback" in guide.lower()
    assert "Train" in guide and "Stop training" in guide and "Return to local mode" in guide
    assert "gradients" in guide and "Holochain" in guide and "reader" in guide
    assert "peak" in guide and "trainable layer" in guide and "predictions" in guide
    assert not any(obsolete in guide for obsolete in ("Start a model", "Join session", "session ID"))
