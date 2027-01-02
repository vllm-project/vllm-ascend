#!/usr/bin/env python3
"""Fail when the CANN version in a buildwheel Dockerfile does not match the main Dockerfiles.

Only the leading major.minor.patch version is compared, so suffixes such as
``-beta.2`` (manylinux image tag) and ``_20261222201300`` (main CANN image tag)
are ignored. For example, both 9.3.0-beta.2 and 9.3.0_20261222201300 map to 9.3.0.
"""

from __future__ import annotations

import sys
from pathlib import Path

import regex as re

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILES_DIR = ROOT / ".github" / "workflows" / "dockerfiles"

_VERSION_RE = re.compile(r"^(\d+\.\d+\.\d+)")

# buildwheel Dockerfile -> main Dockerfiles it must match.
BUILDWHEEL_TARGETS: dict[str, tuple[str, ...]] = {
    "Dockerfile.buildwheel.310p": ("Dockerfile.310p", "Dockerfile.310p.openEuler"),
    "Dockerfile.buildwheel.a2": ("Dockerfile", "Dockerfile.openEuler"),
    "Dockerfile.buildwheel.a3": ("Dockerfile.a3", "Dockerfile.a3.openEuler"),
    "Dockerfile.buildwheel.a5": ("Dockerfile.a5", "Dockerfile.a5.openEuler"),
}


def extract_cann_version(dockerfile: Path) -> str:
    """Return the core CANN version (major.minor.patch) from the first FROM tag."""
    for line in dockerfile.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("FROM "):
            parts = stripped.split()
            if len(parts) < 2:
                break
            image = parts[1]
            if ":" not in image:
                raise ValueError(f"FROM image {image!r} has no tag")
            tag = image.rsplit(":", 1)[1]
            match = _VERSION_RE.match(tag)
            if not match:
                raise ValueError(f"Cannot parse a CANN version from FROM tag {tag!r}")
            return match.group(1)
    raise ValueError(f"No FROM line found in {dockerfile}")


def collect_versions(root: Path) -> tuple[dict[str, str], list[str]]:
    """Return {dockerfile name: version} and a list of errors."""
    dockerfiles_dir = root / ".github" / "workflows" / "dockerfiles"
    versions: dict[str, str] = {}
    errors: list[str] = []

    main_files = sorted({name for names in BUILDWHEEL_TARGETS.values() for name in names})
    buildwheel_files = list(BUILDWHEEL_TARGETS)

    for name in buildwheel_files:
        path = dockerfiles_dir / name
        if not path.is_file():
            errors.append(f"{path.relative_to(root)}: file not found")
            continue
        try:
            versions[name] = extract_cann_version(path)
        except (OSError, ValueError) as exc:
            errors.append(f"{path.relative_to(root)}: {exc}")

    for name in main_files:
        path = root / name
        if not path.is_file():
            errors.append(f"{name}: file not found")
            continue
        try:
            versions[name] = extract_cann_version(path)
        except (OSError, ValueError) as exc:
            errors.append(f"{name}: {exc}")

    return versions, errors


def check_versions(root: Path) -> list[str]:
    """Validate that main Dockerfiles agree and every buildwheel file matches them."""
    versions, errors = collect_versions(root)

    main_files = sorted({name for names in BUILDWHEEL_TARGETS.values() for name in names})
    main_versions = {name: versions[name] for name in main_files if name in versions}
    if main_versions:
        expected = set(main_versions.values())
        if len(expected) != 1:
            detail = ", ".join(f"{name}={version}" for name, version in sorted(main_versions.items()))
            errors.append(f"main Dockerfiles disagree on the CANN version: {detail}")

    for buildwheel, targets in BUILDWHEEL_TARGETS.items():
        if buildwheel not in versions:
            continue
        buildwheel_version = versions[buildwheel]
        for target in targets:
            if target not in versions:
                continue
            if versions[target] != buildwheel_version:
                errors.append(f"{buildwheel} CANN {buildwheel_version} != {target} CANN {versions[target]}")

    return errors


def main() -> int:
    errors = check_versions(ROOT)
    if errors:
        print("CANN version mismatch:", file=sys.stderr)
        for error in errors:
            print(f"::error::{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
