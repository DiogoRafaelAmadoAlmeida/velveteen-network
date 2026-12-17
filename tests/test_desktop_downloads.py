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
    assert "Project Gutenberg mirror over HTTPS" in hero
    assert "IP address" in hero and "which books you request and when" in hero
    assert "INTERNET_EDUCATION.md" in hero and "Alice, McGuffey and Aesop" in hero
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
        assert "Disconnect Holochain" in guide and "Work offline" not in guide
        assert "Upgrading" in guide and "workspace" in guide
    assert f"{DOWNLOAD}SHA256SUMS" in (ROOT / "README.md").read_text()
