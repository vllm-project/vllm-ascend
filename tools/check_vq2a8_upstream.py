#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify the complete VQ2A8 operator import against its pinned upstream blobs."""

import argparse
import hashlib
import json
from pathlib import Path

MANIFEST_PATH = Path("csrc/upstream/vq2a8_gs32.json")


def verify_sources(repo, manifest_path=None):
    repo = Path(repo).resolve()
    manifest_path = repo / MANIFEST_PATH if manifest_path is None else Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported VQ2A8 upstream manifest version")
    vendor = repo / manifest["vendor_directory"]
    vendor.resolve().relative_to(repo)
    expected = set()
    errors = []
    operator_files = 0
    for entry in manifest["files"]:
        path = repo / entry["path"]
        path.resolve().relative_to(repo)
        if entry["path"] in expected:
            errors.append(f"Duplicate manifest path: {entry['path']}")
        expected.add(entry["path"])
        if path.is_relative_to(vendor):
            operator_files += 1
        if not path.is_file():
            errors.append(f"Missing upstream file: {entry['path']}")
            continue
        data = path.read_bytes()
        blob_header = f"blob {len(data)}\0".encode()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            errors.append(f"Upstream SHA256 mismatch: {entry['path']}")
        if hashlib.sha1(blob_header + data).hexdigest() != entry["git_blob"]:
            errors.append(f"Upstream Git blob mismatch: {entry['path']}")
    if operator_files != manifest["operator_file_count"]:
        errors.append("Operator file count does not match the manifest")
    for path in vendor.rglob("*"):
        # Python test execution may leave bytecode; it is not vendored source.
        if path.is_file() and "__pycache__" not in path.relative_to(vendor).parts:
            relative = path.relative_to(repo).as_posix()
            if relative not in expected:
                errors.append(f"Unexpected file in upstream operator directory: {relative}")
    return {
        "commit": manifest["upstream"]["commit"],
        "operator_tree": manifest["upstream"]["operator_tree"],
        "operator_files": operator_files,
        "total_files": len(expected),
        "errors": errors,
        "scope": "source provenance only; not compilation or NPU execution proof",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    try:
        result = verify_sources(args.repo)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"VQ2A8 upstream verification failed: {error}\n")
    print(json.dumps(result, indent=2))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
