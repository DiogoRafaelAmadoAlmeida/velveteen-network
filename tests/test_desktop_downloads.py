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
    controls = hero.split('<div class="actions">', 1)[1].split('<p class="quick">', 1)[0]
    selector, installers = controls.split('<div class="installers">')
    assert '<nav class="os-switch" aria-label="Operating system">' in selector
    assert re.findall(r'<a href="([^"]+)"( aria-current="page")?>([^<]+)</a>', selector) == [
        ("#desktop" if page == name else f"{name}.html#desktop", ' aria-current="page"' if page == name else "", label)
        for name, label in (("index", "Linux"), ("macos", "Mac"))
    ]
    assert all(url in installers for url in files)
    assert 'src="velveteen.png"' in hero and (ROOT / "docs/velveteen.png").is_file()
    assert 'href="onboarding.css"' in raw and (ROOT / "docs/onboarding.css").is_file()
    assert "Online chat" in hero and "review what you’ll share" in hero
    assert "Join Velveteen Network" in hero and "Quit" in hero and "At each launch" in hero
    assert "Use public text only" in hero and "reveal your prompts" in hero
    assert "Chat messages stay out of training" in hero and "signed profile" in hero
    assert "The reader starts off" in hero and "Train</strong> and confirm" in hero
    assert "Stop training" in hero and "Disconnect and quit" in hero and "close the app" in hero
    assert "still help others train" in hero and "Earlier local training workspaces stay on disk" in hero
    assert "Project Gutenberg mirror over HTTPS" in hero
    assert "IP address" in hero and "which books you request and when" in hero
    assert "INTERNET_EDUCATION.md" in hero and "new English books" in hero
    assert "machine-readable catalog" in hero and "daily while training" in hero
    assert "metadata" in hero and "U.S. public domain" in hero and "local rights" in hero
    assert "bias" in hero and "skips duplicates" in hero and "SHA-256" in hero
    assert "revisits previously sampled books from the beginning" in hero
    assert "all eligible passages" in hero and "checks reserved text separately" in hero
    assert "saves its position after each decision" in hero and "confirm to resume" in hero
    assert "adjusts the learning rate" in hero and "Only verified improvements advance the generation" in hero
    assert "Include six other subjects" in hero and "books only" in hero
    assert "Learning Health" in hero and "MODEL_PARALLEL.md#adaptive-reading" in hero
    assert "Online · Catch-up" in hero and "MODEL_PARALLEL.md#asynchronous-catch-up" in hero
    assert "waiting for disk space" in raw and "failed learning check" in raw
    assert "retries and spaced reviews" in hero and "256 tokens" in hero
    assert "MODEL_PARALLEL.md#automatic-layer-tests" in raw and "one extra layer" in raw
    assert "INTERNET_EDUCATION.md#mixed-curriculum" in raw and "separate position and learning rate" in raw
    assert "Joining starts permanent cleanup of superseded weights" in hero
    assert "MODEL_PARALLEL.md#distributed-weight-cleanup" in raw
    assert "reuse verified records while the app stays open" in raw
    assert "development build only" not in raw.lower()
    assert "INTERNET_EDUCATION.md#reading-progress-and-chat" in hero
    assert "In development on GitHub" not in hero and "not in the installers" not in hero
    assert "as soon as any upload and required checks finish" in hero
    assert "Training can still pause" in hero and "memory, storage" in hero
    assert "rotates through" not in hero
    assert "verified cached copies" in hero and "retries" in hero and "never falls back to the CC0 sample" in hero
    assert "separate browser dashboard and legacy training workflows" in raw
    assert "Optional browser features" in raw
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
        assert "revisits previously sampled books from the beginning" in guide
        assert "reserved passages separately without training on them" in guide
        assert "INTERNET_EDUCATION.md#reading-progress-and-chat" in guide
        for label in ("Book progress", "Accepted updates", "Learning rate"):
            assert f"**{label}**" in guide and label in (ROOT / "src/velveteen/static/parallel.html").read_text()
        assert "Stop training" in guide and "close the app" in guide
        assert "Join Velveteen Network" in guide and "Disconnect and quit" in guide
        assert "as soon as any upload and required checks finish" in guide
        assert "Upgrading" in guide and "workspace" in guide
        assert "Include six other subjects" in guide and "Joining starts [automatic cleanup]" in guide
        assert "permanently removes superseded weights" in guide and "Current model copies" in guide
        assert "reuse verified records while the app stays open" in guide
    assert f"{DOWNLOAD}SHA256SUMS" in (ROOT / "README.md").read_text()


def test_online_chat_selects_the_latest_verified_generation():
    for path in ("README.md", "MODEL_PARALLEL.md", "desktop/README.md"):
        guide = (ROOT / path).read_text()
        assert f"v{VERSION}" in guide and "**Network generation**" in guide and "**Local generation**" in guide
        assert "latest fully verified generation available" in guide
        assert "same generation" in guide and "lower loss" in guide and "more layers" in guide and "revision ID" in guide
        assert "cannot yet reach or verify all" in guide


def test_desktop_and_browser_guides_distinguish_discovery_from_the_original_readers():
    readers = (ROOT / "INTERNET_EDUCATION.md").read_text()
    desktop, legacy = readers.split("### Legacy browser learning")
    assert f"v{VERSION}" in desktop and "entire prepared book" in desktop
    assert "three consecutive rejections" in desktop and "two consecutive acceptances" in desktop
    assert "Join Velveteen Network" in desktop and "Disconnect and quit" in desktop
    assert "Train** and confirm" in desktop and "Stop training**" in desktop
    assert "Train Velveteen now" in legacy and "Stop training now" in legacy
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
        assert "Learning Health → Network retention" in section
        assert "Each computer switches only when its own checks pass" in section
        assert "Upgrade active readers first" in section
        assert "back up each workspace separately" in section
        assert "MODEL_PARALLEL.md#recovery-after-v0115-alpha" in section
        assert all(key in section for key in ("Enter", "Shift+Enter", "Send prompt"))
        assert "Join Velveteen Network" in section and "Disconnect and quit" in section
        assert "previous distributed workspace" in section and "earlier local training history" in section
        assert "never publishes your earlier local checkpoints automatically" in section
        for obsolete in ("Private local chat", "Open online chat", "Return to local mode", "Connect to Holochain",
                         "Train Velveteen now", "Mixture of Experts", "optional distributed mode"):
            assert obsolete not in hero + section
        assert "All communication between participants goes through Holochain" in section
        assert "signed public profile" in section and "automatically finds other computers" in section
        assert "copies on other computers can remain" in section
        assert "Use public text only" in section and "intermediate values and gradients" in section
        assert "Before each reply" in section and "signed updates" in section and "fixed set of test passages" in section
        assert "latest fully verified generation available" in section
        assert "same generation" in section and "lower loss on those passages" in section
        assert "more layers" in section and "revision ID" in section and "never blends competing versions" in section
        assert "Network generation" in section and "signed history" in section and "training off" in section
        assert "Local generation" in section and "cannot yet reach or verify all the weights" in section
        assert "Disconnected computers can see different values" in section
        assert "no other computers are online" in section and "saved shared layers" in section
        assert "packaged checkpoint" in section and "reconnect automatically" in section
        assert "Any participant" in section and "Only then does this computer download books" in section
        assert "Stop training" in section and "still compute for others" in section
        assert "last reader" in section and "new online lessons pause" in section
        assert "memory, storage and CPU time" in section and "reachable copy of every layer" in section
        assert "Unique weights" in section and "Replicas" in section and "current copies" in section
        assert "previous peak" in section and "one trainable layer per additional computer" in section
        assert "enough capacity" in section and "initially preserves the model’s predictions" in section
        assert not re.search(r"\b(starter|host|session)\b", section, re.IGNORECASE)
    assert sections[0] == sections[1]


@pytest.mark.parametrize("name", ["README.md", "desktop/README.md"])
def test_desktop_readmes_describe_one_shared_chat_and_separate_book_consent(name):
    guide = (ROOT / name).read_text()
    guide = guide.split("## About the project")[0].split("## Legacy browser workflows")[0]
    assert "MODEL_PARALLEL.md" in guide and "Join Velveteen Network" in guide and "Quit" in guide
    assert "Online chat" in guide and "Use public text only" in guide
    assert "no other computers are online" in guide and "saved shared layers" in guide
    assert "Earlier local training workspaces stay on disk" in guide and "reconnect automatically" in guide
    assert "Train" in guide and "Stop training" in guide and "Disconnect and quit" in guide
    assert "gradients" in guide and "Holochain" in guide and "reader" in guide
    assert "peak" in guide and "trainable layer" in guide and "predictions" in guide
    for obsolete in ("Start a model", "Join session", "session ID", "Private local chat", "Return to local mode",
                     "Open online chat", "Connect to Holochain", "Train Velveteen now"):
        assert obsolete not in guide


@pytest.mark.parametrize("name", ["README.md", "docs/index.html", "docs/macos.html"])
def test_guides_explain_independent_storage_controls_and_upgrade_safety(name):
    guide = (ROOT / name).read_text()
    if name.endswith(".html"):
        assert 'href="#limits"' in guide and 'id="limits"' in guide
        guide = guide.split('id="limits">', 1)[1].split("</article>", 1)[0]
    else:
        guide = guide.split("### Set independent RAM and disk limits", 1)[1].split("## About the project", 1)[0]
    dashboard = (ROOT / "src/velveteen/static/parallel.html").read_text()
    for label in ("Cached weights in RAM", "Weights on disk", "Review disk limit", "Freed since launch"):
        assert label in dashboard and label in guide
    assert "full detected maximum" in guide and "saved limits stay in place" in guide
    assert "2 GiB steps" in guide and "installed RAM" in guide and "container limits" in guide
    assert "1 GiB" in guide and "workspace drive" in guide and "already used by these weights" in guide
    assert "operating system and other apps" in guide
    assert "additional RAM" in guide and "additional disk space" in guide
    assert "raise the disk limit while the reader is running" in guide
    assert "Stop training before changing RAM or reducing the disk limit" in guide
    assert "fit the stored weights" in guide and "leaves RAM unchanged" in guide
    assert "automatically discard rejected candidates" in guide and "also runs the update" in guide
    assert "Older clients may still save rejected weights" in guide
    assert "every weight saved before the upgrade" not in guide
    assert "permanently removes superseded weights" in guide and "files saved before the upgrade" in guide
    assert "independently measured subject scores" in guide and "even with training off" in guide
    assert "current model, signed history, original baseline and reading progress" in guide
    assert "Scores cannot restore earlier models" in guide
    assert "Current model copies" in guide and "Current model copies" in dashboard
