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
    files = [f"{DOWNLOAD}{prefix}-{suffix}" for suffix in suffixes]
    assert re.findall(r'<a [^>]*href="([^"]+)" download[ >]', hero) == files
    assert f'href="{DOWNLOAD}SHA256SUMS"' in hero
    assert f'href="{RELEASE}/tag/v{VERSION}"' in hero
    for url in files:
        assert url in (ROOT / "README.md").read_text()
    assert 'href="#join"' in hero and 'id="join"' in raw
    assert 'src="velveteen.png"' in hero and (ROOT / "docs/velveteen.png").is_file()
    assert 'href="onboarding.css"' in raw and (ROOT / "docs/onboarding.css").is_file()
    assert "Training starts off" in hero and "earlier offline learning" in hero
    if page == "macos":
        assert 'aria-describedby="gatekeeper"' in hero and 'id="gatekeeper"' in hero
        assert "macOS 14+" in hero and "Apple Silicon" in hero
        assert "ad-hoc signed" in hero and "no Apple notarization" in hero
        assert "Gatekeeper" in hero and "https://support.apple.com/en-us/102445" in hero
    else:
        assert "glibc 2.34" in hero and "x86_64" in hero
