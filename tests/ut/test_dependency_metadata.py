# SPDX-License-Identifier: Apache-2.0

"""Check packaging dependencies independently of documentation content."""

import unittest
from pathlib import Path

import regex as re

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DEPENDENCIES = ("torch", "torch-npu", "torchvision", "triton-ascend")
PINNED_FRAMEWORK_DEPENDENCIES = (
    "torch",
    "torch-npu",
    "torchvision",
    "torchaudio",
    "triton-ascend",
)


def _read(path: str) -> str:
    return (REPO_ROOT / path).read_text(encoding="utf-8")


def _requirements_versions() -> dict[str, str]:
    versions = {}
    for name, version in re.findall(
        r"^(torch|torch-npu|torchvision|torchaudio|triton-ascend)==([^\s;]+)$",
        _read("requirements.txt"),
        flags=re.MULTILINE,
    ):
        versions[name] = version
    return versions


def _pyproject_versions() -> dict[str, str]:
    build_system = re.search(r"(?ms)^\[build-system\][ \t]*$(.*?)(?=^\[|\Z)", _read("pyproject.toml"))
    if build_system is None:
        raise AssertionError("Missing [build-system] in pyproject.toml")

    versions = {}
    for name, version in re.findall(
        r'"(torch|torch-npu|torchvision|triton-ascend)==([^";]+)"',
        build_system.group(1),
    ):
        versions[name] = version
    return versions


class DependencyMetadataTest(unittest.TestCase):
    def test_core_dependency_versions_match_repository_metadata(self):
        requirements = _requirements_versions()
        core_requirements = {package: requirements[package] for package in CORE_DEPENDENCIES}
        self.assertEqual(set(requirements), set(PINNED_FRAMEWORK_DEPENDENCIES))
        self.assertEqual(_pyproject_versions(), core_requirements)


if __name__ == "__main__":
    unittest.main()
