# SPDX-License-Identifier: Apache-2.0
"""Load an explicitly built bundle without importing the TileLang compiler."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import torch


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_path(root, relative, checksum):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or sha256(path) != checksum:
        raise ValueError(f"Invalid ChunkGDN artifact: {relative}")
    return path


def load_artifacts(root, post_norm):
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["format"] != 1:
        raise ValueError("Unsupported ChunkGDN bundle format")
    for package in ("torch", "torch-npu"):
        if importlib.metadata.version(package) != manifest["abi"][package]:
            raise RuntimeError(f"Rebuild ChunkGDN for the installed {package}")
    if (
        Path(os.environ.get("ASCEND_HOME_PATH", "/missing")).resolve()
        != Path(manifest["toolchain"]["cann_root"]).resolve()
    ):
        raise RuntimeError("Activate the CANN toolchain used to build ChunkGDN, or rebuild")
    source = Path(__file__).resolve().parent
    for name, checksum in manifest["runtime_sources"].items():
        checked_path(source, name, checksum)
    bridge = manifest["bridge"]
    torch.ops.load_library(str(checked_path(root, bridge["path"], bridge["sha256"])))
    names = ("prepare", "ho_norm" if post_norm else "ho_core")
    entries = {name: manifest["entries"][name] for name in names}
    handles = {}
    for name, entry in entries.items():
        path = checked_path(root, entry["path"], entry["sha256"])
        handles[name] = torch.ops.ascend_tilelang_gdn.load_kernel(
            str(path), "fused_chunkgdn_" + name, len(entry["inputs"]) + len(entry["outputs"]), len(entry["scalars"])
        )
    return entries, handles
