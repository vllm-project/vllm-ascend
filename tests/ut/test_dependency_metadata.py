# SPDX-License-Identifier: Apache-2.0

"""Check packaging dependencies independently of documentation content."""

import unittest
from pathlib import Path

import regex as re
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DEPENDENCIES = ("torch", "torch-npu", "triton-ascend")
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
    versions = {}
    for name, version in re.findall(
        r'"(torch|torch-npu|triton-ascend)==([^";]+)"',
        _read("pyproject.toml"),
    ):
        versions[name] = version
    return versions


def _pinned_fastokens_version(path: str, pattern: str) -> str:
    matches = re.findall(pattern, _read(path), flags=re.MULTILINE)
    if len(matches) != 1:
        raise AssertionError(f"Expected exactly one fastokens pin in {path}, found {matches}")
    return matches[0]


class DependencyMetadataTest(unittest.TestCase):
    def test_core_dependency_versions_match_repository_metadata(self):
        requirements = _requirements_versions()
        core_requirements = {package: requirements[package] for package in CORE_DEPENDENCIES}
        self.assertEqual(set(requirements), set(PINNED_FRAMEWORK_DEPENDENCIES))
        self.assertEqual(_pyproject_versions(), core_requirements)

    def test_fastokens_version_satisfies_upstream_vllm(self):
        req_version = _pinned_fastokens_version("requirements.txt", r"^fastokens===?([^\s;#]+)")
        pyproject_version = _pinned_fastokens_version("pyproject.toml", r'"fastokens===?([^";]+)"')
        self.assertEqual(
            req_version,
            pyproject_version,
            "fastokens version in requirements.txt and pyproject.toml must match.",
        )

        try:
            from vllm.tokenizers import fastokens as vllm_fastokens
        except ImportError:
            # Older vLLM release tags in dual-version CI may not provide vllm.tokenizers.fastokens.
            return

        min_version = getattr(vllm_fastokens, "_MIN_FASTOKENS_VERSION", None)
        if min_version is None:
            return

        self.assertGreaterEqual(
            Version(req_version),
            Version(min_version),
            f"fastokens pinned in requirements.txt/pyproject.toml ({req_version}) "
            f"is lower than upstream vLLM's _MIN_FASTOKENS_VERSION ({min_version}). "
            "Please upgrade fastokens in both requirements.txt and pyproject.toml.",
        )


if __name__ == "__main__":
    unittest.main()
