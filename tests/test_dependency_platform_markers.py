from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TORCH = {
    "linux": "2.15.0+cpu",
    "darwin": "2.15.0",
}


def _requirements_from_file(path: Path) -> list[Requirement]:
    return [
        Requirement(line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#") and not line.startswith("--")
    ]


def test_torch_platform_markers_match_in_all_dependency_files():
    files = [
        _requirements_from_file(ROOT / "requirements.txt"),
        _requirements_from_file(ROOT / "requirements.lock"),
    ]
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    files.append([Requirement(item) for item in project["project"]["dependencies"]])

    for sys_platform, expected_version in EXPECTED_TORCH.items():
        environment = default_environment()
        environment["sys_platform"] = sys_platform
        for requirements in files:
            selected = [
                requirement
                for requirement in requirements
                if requirement.name.lower() == "torch"
                and requirement.marker is not None
                and requirement.marker.evaluate(environment)
            ]
            assert len(selected) == 1
            assert str(selected[0].specifier) == f"=={expected_version}"
