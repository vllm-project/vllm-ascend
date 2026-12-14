#!/usr/bin/env python3
"""Tests for tools/check_dockerfile_cann_version.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_MODULE_PATH = Path(__file__).resolve().parent.parent / "check_dockerfile_cann_version.py"
_SPEC = importlib.util.spec_from_file_location("check_dockerfile_cann_version", _MODULE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

BUILDWHEEL_TARGETS = _MODULE.BUILDWHEEL_TARGETS
check_versions = _MODULE.check_versions
extract_cann_version = _MODULE.extract_cann_version

CORE_VERSION = "1.2.3"
OTHER_VERSION = "1.2.4"


def _make_repo(tmp_path: Path, versions: dict[str, str]) -> Path:
    dockerfiles_dir = tmp_path / ".github" / "workflows" / "dockerfiles"
    dockerfiles_dir.mkdir(parents=True)
    for name, tag_version in versions.items():
        if name.startswith("Dockerfile.buildwheel."):
            content = f"FROM quay.io/ascend/manylinux:{tag_version}-910b-manylinux_2_34-py3.12\n"
            path = dockerfiles_dir / name
        else:
            content = f"FROM swr.example/cann:{tag_version}-910b-ubuntu22.04-py3.12\n"
            path = tmp_path / name
        path.write_text(content + "RUN true\n", encoding="utf-8")
    return tmp_path


def _base_versions(tag_version: str) -> dict[str, str]:
    files = ["Dockerfile", "Dockerfile.openEuler", "Dockerfile.310p", "Dockerfile.310p.openEuler"]
    files += ["Dockerfile.a3", "Dockerfile.a3.openEuler", "Dockerfile.a5", "Dockerfile.a5.openEuler"]
    versions = {name: tag_version for name in files}
    for buildwheel in BUILDWHEEL_TARGETS:
        versions[buildwheel] = tag_version
    return versions


def extract_cann_version_for_text(tmp_path: Path, tag: str) -> str:
    path = tmp_path / "Dockerfile.test"
    path.write_text(f"FROM quay.io/ascend/manylinux:{tag}\n", encoding="utf-8")
    return extract_cann_version(path)


def test_suffixes_are_ignored(tmp_path: Path) -> None:
    assert extract_cann_version_for_text(tmp_path, f"{CORE_VERSION}-pre1-310p-manylinux") == CORE_VERSION
    assert extract_cann_version_for_text(tmp_path, f"{CORE_VERSION}_build123-310p") == CORE_VERSION


def test_matching_core_versions_pass(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path, _base_versions(CORE_VERSION))
    assert check_versions(repo) == []


def test_buildwheel_mismatch_fails(tmp_path: Path) -> None:
    versions = {
        "Dockerfile": f"{CORE_VERSION}_build123",
        "Dockerfile.openEuler": f"{CORE_VERSION}_build123",
        "Dockerfile.buildwheel.a2": f"{OTHER_VERSION}-pre1",
    }
    repo = _make_repo(tmp_path, versions)
    errors = check_versions(repo)
    assert any(
        f"Dockerfile.buildwheel.a2 CANN {OTHER_VERSION} != Dockerfile CANN {CORE_VERSION}" in error for error in errors
    )


def test_main_dockerfiles_disagree_fails(tmp_path: Path) -> None:
    versions = _base_versions(f"{CORE_VERSION}_build123")
    versions["Dockerfile.310p"] = f"{OTHER_VERSION}_build456"
    versions["Dockerfile.buildwheel.310p"] = f"{CORE_VERSION}-pre1"
    repo = _make_repo(tmp_path, versions)
    errors = check_versions(repo)
    assert any("main Dockerfiles disagree" in error for error in errors)


def test_unparseable_from_fails(tmp_path: Path) -> None:
    path = tmp_path / "Dockerfile.bad"
    path.write_text("FROM ubuntu:22.04\n", encoding="utf-8")
    try:
        extract_cann_version(path)
    except ValueError as exc:
        assert "Cannot parse a CANN version" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_missing_from_fails(tmp_path: Path) -> None:
    path = tmp_path / "Dockerfile.empty"
    path.write_text("RUN true\n", encoding="utf-8")
    try:
        extract_cann_version(path)
    except ValueError as exc:
        assert "No FROM line found" in str(exc)
    else:
        raise AssertionError("expected ValueError")
